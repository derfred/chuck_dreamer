// Package relay is the in-process WHIP->WHEP WebRTC relay (architecture §4.2).
//
// Ingest: the Pi's whipclientsink POSTs a WHIP offer to /whip/ingest on the
// tailnet-only listener; Pion terminates the session and, on OnTrack, copies
// incoming RTP into the stream's PERMANENT shared TrackLocalStaticRTP. Viewer:
// a browser POSTs a WHEP offer to /whep behind oauth2-proxy; the stream's track
// is added to a per-viewer PeerConnection.
//
// There are several streams, each named (?stream=): `pi`, the Pi's own camera,
// and `arm-<name>`, the arm's cameras, which the Pi pulls from chuckd and sends
// the same way. Each stream has a single active ingest and fans out to N
// viewers, independently of the others. A request that names no stream is for
// `pi`, as before there were several.
//
// Two separate webrtc.APIs because the two legs have different reachability
// (§5.1): the ingest plane advertises the pod's tailnet address (the
// Tailscale sidecar's 100.x IP), the viewer plane advertises the node public
// IPs on the media NodePort.
package relay

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"regexp"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/ice/v4"
	"github.com/pion/interceptor"
	"github.com/pion/rtcp"
	"github.com/pion/webrtc/v4"
)

// h264Codec is registered on both ingest and viewer MediaEngines. The fmtp
// matches whipclientsink's default H.264 output (constrained-baseline,
// non-interleaved). Keep FESSEL_H264_FMTP aligned with what the Pi's encoder
// actually emits — GStreamer answerers are strict about profile matching.
var h264Codec = webrtc.RTPCodecParameters{
	RTPCodecCapability: webrtc.RTPCodecCapability{
		MimeType:     webrtc.MimeTypeH264,
		ClockRate:    90000,
		SDPFmtpLine:  envOr("FESSEL_H264_FMTP", "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f"),
		RTCPFeedback: []webrtc.RTCPFeedback{{Type: "nack"}, {Type: "nack", Parameter: "pli"}, {Type: "goog-remb"}},
	},
	PayloadType: 102,
}

// stunConfig is the default-gathering fallback (localhost / podip mode).
var stunConfig = webrtc.Configuration{
	ICEServers: []webrtc.ICEServer{{URLs: []string{"stun:stun.l.google.com:19302"}}},
}

// pcConfig picks the PeerConnection configuration for a plane. With an
// explicit NAT1To1 advertisement there is nothing STUN could add — its srflx
// candidate is the node's SNAT egress on a random port (unreachable inbound,
// the exact candidate that misleads off-cluster browsers) — and the STUN
// round-trip delays every non-trickle answer by seconds. Skip it.
func pcConfig(c ICEConfig) webrtc.Configuration {
	if len(c.NAT1To1IPs) > 0 {
		return webrtc.Configuration{}
	}
	return stunConfig
}

// ICEConfig captures how a plane advertises itself:
//   - viewer: the browser reaches WebRTC media via a NodePort on the node's
//     public IP. Pion must advertise those public IPs (NAT1To1) on the fixed
//     NodePort (UDPMuxPort), not the unroutable pod IP.
//   - ingest: the Pi reaches the relay over the tailnet; Pion advertises the
//     pod's tailnet address on a fixed port.
//
// A zero ICEConfig means "default gathering" (host candidates from all
// interfaces) — correct for localhost / integration-cluster (podip) use.
type ICEConfig struct {
	NAT1To1IPs []string
	UDPMuxPort int
}

type viewer struct {
	pc     *webrtc.PeerConnection
	stream *stream
}

// DefaultStream is the stream of a request that names none: the Pi's own camera.
const DefaultStream = "pi"

// MaxStreams bounds how many streams the relay (and the controllers) keep.
const MaxStreams = 32

// ErrTooManyStreams: a stream beyond MaxStreams was asked for.
var ErrTooManyStreams = errors.New("too many live streams")

// streamRE matches fessel_schemas.LIVE_STREAM_PATTERN.
var streamRE = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]{0,31}$`)

// ValidStream reports whether name is a well-formed stream id; whether the Pi
// sends such a stream is for supervisor to say, on activation.
func ValidStream(name string) bool { return streamRE.MatchString(name) }

// stream is one live stream's ingest and viewers. Guarded by Relay.mu.
type stream struct {
	name       string
	ingestPC   *webrtc.PeerConnection
	ingestSSRC uint32
	ingestID   int64
	live       bool
	liveWait   []chan struct{}

	viewers map[int64]*viewer

	// track is PERMANENT: created with the stream and never swapped. Every
	// ingest OnTrack writes its RTP into this same track, so viewers stay bound
	// across Pi reconnects — a viewer's PeerConnection survives the Pi dropping
	// and coming back. A fresh track per ingest would silently orphan every
	// already-connected viewer.
	track *webrtc.TrackLocalStaticRTP
}

type Relay struct {
	mu      sync.RWMutex
	streams map[string]*stream
	// Of every viewer of every stream, by session id (for DELETE /whep/{id}).
	viewers map[int64]*viewer

	sessions atomic.Int64

	ingestAPI  *webrtc.API
	viewerAPI  *webrtc.API
	ingestConf webrtc.Configuration
	viewerConf webrtc.Configuration

	metrics *Metrics

	// onViewerCount is invoked (outside the lock) whenever a stream's viewer
	// count changes; the activation controllers hook the idle timeout here.
	onViewerCount atomic.Pointer[func(stream string, count int)]
}

func New(ingestICE, viewerICE ICEConfig, metrics *Metrics) (*Relay, error) {
	ingestAPI, err := buildAPI(ingestICE)
	if err != nil {
		return nil, fmt.Errorf("ingest api: %w", err)
	}
	viewerAPI, err := buildAPI(viewerICE)
	if err != nil {
		return nil, fmt.Errorf("viewer api: %w", err)
	}
	if metrics == nil {
		metrics = NopMetrics()
	}
	r := &Relay{
		ingestAPI:  ingestAPI,
		viewerAPI:  viewerAPI,
		ingestConf: pcConfig(ingestICE),
		viewerConf: pcConfig(viewerICE),
		streams:    map[string]*stream{},
		viewers:    map[int64]*viewer{},
		metrics:    metrics,
	}
	// The Pi's own stream is always there.
	r.mu.Lock()
	_, err = r.streamLocked(DefaultStream)
	r.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return r, nil
}

// streamLocked returns the named stream, making it on first use. Caller must
// hold r.mu for writing.
func (r *Relay) streamLocked(name string) (*stream, error) {
	if s, ok := r.streams[name]; ok {
		return s, nil
	}
	if len(r.streams) >= MaxStreams {
		return nil, ErrTooManyStreams
	}
	track, err := webrtc.NewTrackLocalStaticRTP(h264Codec.RTPCodecCapability, "video", "fessel-"+name)
	if err != nil {
		return nil, fmt.Errorf("shared track of %s: %w", name, err)
	}
	s := &stream{name: name, track: track, viewers: map[int64]*viewer{}}
	r.streams[name] = s
	return s, nil
}

func (r *Relay) stream(name string) (*stream, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.streamLocked(name)
}

// SetViewerCountHook registers the callback the controllers use for the idle
// timeout. Must be set before serving.
func (r *Relay) SetViewerCountHook(fn func(stream string, count int)) { r.onViewerCount.Store(&fn) }

func buildAPI(c ICEConfig) (*webrtc.API, error) {
	var mux ice.UDPMux
	if c.UDPMuxPort != 0 {
		conn, err := net.ListenUDP("udp", &net.UDPAddr{Port: c.UDPMuxPort})
		if err != nil {
			return nil, fmt.Errorf("bind udp mux :%d: %w", c.UDPMuxPort, err)
		}
		mux = ice.NewUDPMuxDefault(ice.UDPMuxParams{UDPConn: conn})
		slog.Info("ICE UDP mux bound", "port", c.UDPMuxPort, "nat1to1", c.NAT1To1IPs)
	}
	var se webrtc.SettingEngine
	if len(c.NAT1To1IPs) > 0 {
		// Advertise every candidate IP (e.g. all worker public IPs behind the
		// NodePort). The browser tries all; whichever node the pod runs on is
		// the one that answers.
		se.SetNAT1To1IPs(c.NAT1To1IPs, webrtc.ICECandidateTypeHost)
	}
	if mux != nil {
		se.SetICEUDPMux(mux)
	}
	return newAPI(se)
}

// newAPI builds a webrtc.API with H.264 (+ Opus, see below) registered and the
// default interceptors (NACK / RTCP reports / TWCC — the TWCC receiver
// feedback is what the Pi's rtpgccbwe needs to rate-adapt on a lossy link).
func newAPI(se webrtc.SettingEngine) (*webrtc.API, error) {
	m := &webrtc.MediaEngine{}
	if err := m.RegisterCodec(h264Codec, webrtc.RTPCodecTypeVideo); err != nil {
		return nil, err
	}
	// Register Opus even though no audio is relayed yet. Spec-compliant WHEP
	// clients offer an audio m-line; with no audio codec Pion answers it as a
	// port-0 rejected section with no ice-ufrag, which GStreamer's webrtcbin
	// refuses. Registering Opus makes Pion emit a well-formed (inactive) audio
	// m-line instead.
	if err := m.RegisterCodec(webrtc.RTPCodecParameters{
		RTPCodecCapability: webrtc.RTPCodecCapability{
			MimeType: webrtc.MimeTypeOpus, ClockRate: 48000, Channels: 2,
			SDPFmtpLine: "minptime=10;useinbandfec=1",
		},
		PayloadType: 111,
	}, webrtc.RTPCodecTypeAudio); err != nil {
		return nil, err
	}
	i := &interceptor.Registry{}
	if err := webrtc.RegisterDefaultInterceptors(m, i); err != nil {
		return nil, err
	}
	// WithSettingEngine is what actually applies the NAT1To1 advertisement and
	// the UDP mux. Omitting it (the prototype's silent bug) leaves every plane
	// on default gathering — pod-IP host candidates + STUN srflx on ephemeral
	// ports — which happens to work in-cluster and on loopback, so only a real
	// off-cluster viewer ever notices.
	return webrtc.NewAPI(
		webrtc.WithMediaEngine(m),
		webrtc.WithInterceptorRegistry(i),
		webrtc.WithSettingEngine(se),
	), nil
}

// --- observability ------------------------------------------------------------

// IngestLive reports whether the named stream's ingest is live.
func (r *Relay) IngestLive(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	s, ok := r.streams[name]
	return ok && s.live
}

// ViewerCount is the number of viewers of the named stream.
func (r *Relay) ViewerCount(name string) int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if s, ok := r.streams[name]; ok {
		return len(s.viewers)
	}
	return 0
}

// TotalViewers is the number of viewers of all streams.
func (r *Relay) TotalViewers() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.viewers)
}

// Status is the health monitor's view of the relay: whether the Pi's own
// camera is live, and how many watch anything.
func (r *Relay) Status() Status { return Status{r} }

type Status struct{ r *Relay }

func (s Status) IngestLive() bool { return s.r.IngestLive(DefaultStream) }
func (s Status) ViewerCount() int { return s.r.TotalViewers() }

// WaitIngest blocks until the named stream's ingest is live or ctx is done;
// reports whether it became live. This is what lets the /whep handler block
// until the WHIP ingest is established or live_activation_timeout expires
// (§2.3).
func (r *Relay) WaitIngest(ctx context.Context, name string) bool {
	r.mu.Lock()
	s, err := r.streamLocked(name)
	if err != nil {
		r.mu.Unlock()
		return false
	}
	if s.live {
		r.mu.Unlock()
		return true
	}
	ch := make(chan struct{})
	s.liveWait = append(s.liveWait, ch)
	r.mu.Unlock()
	select {
	case <-ch:
		return true
	case <-ctx.Done():
		return false
	}
}

// setLiveLocked updates a stream's liveness and wakes WaitIngest callers on a
// rising edge. Caller must hold r.mu.
func (r *Relay) setLiveLocked(s *stream, live bool) {
	s.live = live
	if s.name == DefaultStream {
		r.metrics.SetIngestLive(live)
	}
	if live {
		for _, ch := range s.liveWait {
			close(ch)
		}
		s.liveWait = nil
	}
}

func (r *Relay) notifyViewerCount(name string) {
	r.metrics.SetViewers(r.TotalViewers())
	if fn := r.onViewerCount.Load(); fn != nil {
		(*fn)(name, r.ViewerCount(name))
	}
}

// --- ingest ---------------------------------------------------------------------

// HandleIngestOffer terminates an ingest WHIP session of the named stream: it
// answers the SDP offer and wires OnTrack into the stream's permanent shared
// track. Returns the SDP answer and a session id for the WHIP Location header.
func (r *Relay) HandleIngestOffer(name, offer, peer string) (answer string, id int64, err error) {
	s, err := r.stream(name)
	if err != nil {
		return "", 0, err
	}
	id = r.sessions.Add(1)
	l := slog.With("dir", "ingest", "stream", name, "session", id, "peer", peer)
	l.Info("WHIP offer received", "bytes", len(offer))

	pc, err := r.ingestAPI.NewPeerConnection(r.ingestConf)
	if err != nil {
		return "", 0, fmt.Errorf("peerconnection: %w", err)
	}
	logCandidates(l, pc)

	// whipclientsink sends media; the relay only receives.
	if _, err := pc.AddTransceiverFromKind(webrtc.RTPCodecTypeVideo,
		webrtc.RTPTransceiverInit{Direction: webrtc.RTPTransceiverDirectionRecvonly}); err != nil {
		_ = pc.Close()
		return "", 0, fmt.Errorf("transceiver: %w", err)
	}

	r.attachIngest(s, id, pc, l)

	answer, err = setRemoteAndAnswer(pc, offer)
	if err != nil {
		_ = pc.Close()
		return "", 0, fmt.Errorf("negotiate: %w", err)
	}
	r.metrics.IngestSessionStarted()
	l.Info("WHIP answered")
	return answer, id, nil
}

// CloseIngest is the WHIP teardown (DELETE) of the named stream: closing its
// current ingest is enough.
func (r *Relay) CloseIngest(name string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if s, ok := r.streams[name]; ok {
		r.closeIngestLocked(s)
	}
}

// CloseIngestSession is the WHIP teardown of the session the Pi was given in
// its Location header; a session that is no longer current is gone already.
func (r *Relay) CloseIngestSession(id int64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, s := range r.streams {
		if s.ingestPC != nil && s.ingestID == id {
			r.closeIngestLocked(s)
		}
	}
}

func (r *Relay) closeIngestLocked(s *stream) {
	if s.ingestPC != nil {
		_ = s.ingestPC.Close()
		s.ingestPC = nil
		r.setLiveLocked(s, false)
	}
}

// attachIngest wires an ingest PeerConnection to its stream's shared track:
// OnTrack copies RTP into the permanent track and logs a throughput heartbeat;
// the connection-state handler clears liveness on drop. It also registers pc
// as the stream's current ingest, closing any prior one (one per stream).
func (r *Relay) attachIngest(s *stream, id int64, pc *webrtc.PeerConnection, l *slog.Logger) {
	pc.OnTrack(func(remote *webrtc.TrackRemote, receiver *webrtc.RTPReceiver) {
		l.Info("ingest track started", "codec", remote.Codec().MimeType,
			"ssrc", uint32(remote.SSRC()), "pt", remote.PayloadType())

		r.mu.Lock()
		s.ingestSSRC = uint32(remote.SSRC())
		r.setLiveLocked(s, true)
		r.mu.Unlock()

		// Drain RTCP on the receiver so interceptors keep working, and send a
		// periodic PLI as a keyframe safety net in addition to the per-viewer
		// PLI on join.
		go r.drainAndKeepAlive(pc, receiver, uint32(remote.SSRC()))

		// Copy incoming RTP into the PERMANENT shared track. The SSRC changes
		// each time the Pi reconnects; TrackLocalStaticRTP rewrites the SSRC
		// downstream per viewer, so viewers keep decoding across reconnects.
		// A 5s throughput line is the heartbeat that says media is actually
		// moving (vs connected-but-silent) — the key signal on a flaky uplink.
		var pkts, bytes uint64
		lastLog := time.Now()
		buf := make([]byte, 1500)
		for {
			n, _, readErr := remote.Read(buf)
			if readErr != nil {
				l.Info("ingest track ended", "err", readErr, "packets", pkts, "bytes", bytes)
				r.mu.Lock()
				if s.ingestPC == pc {
					r.setLiveLocked(s, false)
				}
				r.mu.Unlock()
				return
			}
			pkts++
			bytes += uint64(n)
			r.metrics.IngestRTP(n)
			if now := time.Now(); now.Sub(lastLog) >= 5*time.Second {
				secs := now.Sub(lastLog).Seconds()
				l.Info("ingest media", "kbps", int(float64(bytes)*8/1000/secs), "pps", int(float64(pkts)/secs))
				pkts, bytes, lastLog = 0, 0, now
			}
			if _, writeErr := s.track.Write(buf[:n]); writeErr != nil && writeErr != io.ErrClosedPipe {
				l.Error("shared track write", "err", writeErr)
				return
			}
		}
	})

	pc.OnConnectionStateChange(func(st webrtc.PeerConnectionState) {
		l.Info("ingest connection state", "state", st.String())
		if st == webrtc.PeerConnectionStateFailed || st == webrtc.PeerConnectionStateClosed {
			r.mu.Lock()
			if s.ingestPC == pc {
				s.ingestPC = nil
				r.setLiveLocked(s, false)
			}
			r.mu.Unlock()
		}
	})

	// Replace any prior ingest of this stream (one per stream).
	r.mu.Lock()
	if s.ingestPC != nil {
		l.Warn("replacing existing ingest of the stream")
		_ = s.ingestPC.Close()
	}
	s.ingestPC = pc
	s.ingestID = id
	r.mu.Unlock()
}

// drainAndKeepAlive reads (and discards) RTCP from the ingest receiver and, as
// a keyframe safety net, periodically sends a PLI on the ingest PC.
func (r *Relay) drainAndKeepAlive(pc *webrtc.PeerConnection, receiver *webrtc.RTPReceiver, ssrc uint32) {
	go func() {
		ticker := time.NewTicker(3 * time.Second)
		defer ticker.Stop()
		for range ticker.C {
			if err := pc.WriteRTCP([]rtcp.Packet{&rtcp.PictureLossIndication{MediaSSRC: ssrc}}); err != nil {
				return // PC closed
			}
		}
	}()
	rtcpBuf := make([]byte, 1500)
	for {
		if _, _, err := receiver.Read(rtcpBuf); err != nil {
			return
		}
	}
}

// RequestKeyframe asks the named stream's ingest to produce a fresh keyframe
// (called on viewer join so a late viewer doesn't wait for the next natural
// IDR; §4.2 "PLI on viewer-join").
func (r *Relay) RequestKeyframe(name string) {
	r.mu.RLock()
	var pc *webrtc.PeerConnection
	var ssrc uint32
	if s, ok := r.streams[name]; ok {
		pc, ssrc = s.ingestPC, s.ingestSSRC
	}
	r.mu.RUnlock()
	if pc == nil {
		return
	}
	if err := pc.WriteRTCP([]rtcp.Packet{&rtcp.PictureLossIndication{MediaSSRC: ssrc}}); err != nil {
		slog.Debug("PLI send failed (ingest gone?)", "err", err)
	}
}

// --- viewers --------------------------------------------------------------------

// HandleViewerOffer serves a viewer of the named stream: it adds the stream's
// permanent shared track to a new per-viewer PeerConnection and answers the
// browser's offer. The caller (server) has already run the health gate +
// activation; by the time this is called the ingest is expected live, but a
// viewer connecting before ingest is harmless — the track is permanent.
func (r *Relay) HandleViewerOffer(name, offer, peer string) (answer string, id int64, err error) {
	s, err := r.stream(name)
	if err != nil {
		return "", 0, err
	}
	id = r.sessions.Add(1)
	l := slog.With("dir", "viewer", "stream", name, "session", id, "peer", peer)
	l.Info("WHEP offer received", "bytes", len(offer), "ingest_live", r.IngestLive(name))

	pc, err := r.viewerAPI.NewPeerConnection(r.viewerConf)
	if err != nil {
		return "", 0, fmt.Errorf("peerconnection: %w", err)
	}
	logCandidates(l, pc)

	rtpSender, err := pc.AddTrack(s.track)
	if err != nil {
		_ = pc.Close()
		return "", 0, fmt.Errorf("add track: %w", err)
	}
	// Drain the viewer's RTCP (RRs, PLIs) so interceptors keep processing.
	// When the browser signals loss, forward the PLI upstream to the ingest.
	go func() {
		for {
			pkts, _, err := rtpSender.ReadRTCP()
			if err != nil {
				return
			}
			for _, p := range pkts {
				if _, ok := p.(*rtcp.PictureLossIndication); ok {
					r.RequestKeyframe(name)
				}
			}
		}
	}()

	pc.OnConnectionStateChange(func(st webrtc.PeerConnectionState) {
		l.Info("viewer connection state", "state", st.String())
		if st == webrtc.PeerConnectionStateFailed || st == webrtc.PeerConnectionStateClosed {
			r.removeViewer(id, pc)
		}
	})

	answer, err = setRemoteAndAnswer(pc, offer)
	if err != nil {
		_ = pc.Close()
		return "", 0, fmt.Errorf("negotiate: %w", err)
	}

	v := &viewer{pc: pc, stream: s}
	r.mu.Lock()
	r.viewers[id] = v
	s.viewers[id] = v
	r.mu.Unlock()
	r.metrics.ViewerSessionStarted()
	r.notifyViewerCount(name)

	// Kick a keyframe so the viewer paints immediately.
	r.RequestKeyframe(name)
	l.Info("WHEP answered")
	return answer, id, nil
}

// CloseViewer is the WHEP DELETE teardown for a well-behaved client; PC state
// changes cover misbehaving ones. Session ids are unique across streams.
func (r *Relay) CloseViewer(id int64) {
	r.mu.Lock()
	v, ok := r.viewers[id]
	r.mu.Unlock()
	if ok {
		_ = v.pc.Close()
		r.removeViewer(id, v.pc)
	}
}

func (r *Relay) removeViewer(id int64, pc *webrtc.PeerConnection) {
	r.mu.Lock()
	v, ok := r.viewers[id]
	if !ok || v.pc != pc {
		r.mu.Unlock()
		return
	}
	delete(r.viewers, id)
	delete(v.stream.viewers, id)
	r.mu.Unlock()
	_ = pc.Close()
	r.notifyViewerCount(v.stream.name)
}

// --- helpers --------------------------------------------------------------------

// setRemoteAndAnswer performs the standard non-trickle exchange: set the
// remote offer, create an answer, set it local, and block on ICE gathering so
// the returned SDP is complete.
func setRemoteAndAnswer(pc *webrtc.PeerConnection, offer string) (string, error) {
	if err := pc.SetRemoteDescription(webrtc.SessionDescription{
		Type: webrtc.SDPTypeOffer, SDP: offer,
	}); err != nil {
		return "", err
	}
	answer, err := pc.CreateAnswer(nil)
	if err != nil {
		return "", err
	}
	gatherComplete := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(answer); err != nil {
		return "", err
	}
	<-gatherComplete
	return pc.LocalDescription().SDP, nil
}

// logCandidates records ICE diagnostics: every local candidate gathered (so
// you can confirm the expected nat1To1 address was offered), and the pair Pion
// selects once connected — the single most useful line for "did media take the
// tunnel / the NodePort?".
func logCandidates(l *slog.Logger, pc *webrtc.PeerConnection) {
	pc.OnICECandidate(func(c *webrtc.ICECandidate) {
		if c == nil {
			l.Debug("ICE gathering complete")
			return
		}
		l.Debug("local ICE candidate",
			"type", c.Typ.String(), "addr", fmt.Sprintf("%s:%d", c.Address, c.Port), "proto", c.Protocol.String())
	})
	it := pc.SCTP().Transport().ICETransport()
	it.OnSelectedCandidatePairChange(func(p *webrtc.ICECandidatePair) {
		if p == nil {
			return
		}
		l.Info("ICE candidate pair selected",
			"local", fmt.Sprintf("%s:%d/%s", p.Local.Address, p.Local.Port, p.Local.Typ),
			"remote", fmt.Sprintf("%s:%d/%s", p.Remote.Address, p.Remote.Port, p.Remote.Typ))
	})
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// --- tailnet discovery ------------------------------------------------------------

// tailnetCGNAT is the 100.64.0.0/10 range Tailscale assigns node addresses from.
var tailnetCGNAT = func() *net.IPNet { _, n, _ := net.ParseCIDR("100.64.0.0/10"); return n }()

func findTailnetIP() string {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return ""
	}
	for _, a := range addrs {
		ipn, ok := a.(*net.IPNet)
		if !ok {
			continue
		}
		if ip4 := ipn.IP.To4(); ip4 != nil && tailnetCGNAT.Contains(ip4) {
			return ip4.String()
		}
	}
	return ""
}

// WaitForTailnetIP polls for the tailnet address until it appears or timeout.
// The sidecar's tailscaled takes a few seconds to authenticate and bring up
// tailscale0, so the relay may start before the address exists.
func WaitForTailnetIP(timeout time.Duration) string {
	deadline := time.Now().Add(timeout)
	for {
		if ip := findTailnetIP(); ip != "" {
			return ip
		}
		if time.Now().After(deadline) {
			return ""
		}
		slog.Info("waiting for tailnet interface (tailscale sidecar starting)…")
		time.Sleep(time.Second)
	}
}
