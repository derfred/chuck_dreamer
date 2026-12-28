package server

import (
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/derfred/fessel/webui/internal/storage"
)

func TestIngestPutStoresFile(t *testing.T) {
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	w := do(t, h, "PUT", "/recording-ingest/r1/seg-00001.ts", "segment-bytes", false)
	if w.Code != 201 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	raw, ok := store.Bytes("r1", "seg-00001.ts")
	if !ok || string(raw) != "segment-bytes" {
		t.Fatalf("stored: %q %v", raw, ok)
	}
}

func TestIngestPutIsIdempotent(t *testing.T) {
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	for _, body := range []string{"one", "two"} {
		if w := do(t, h, "PUT", "/recording-ingest/r1/index.m3u8", body, false); w.Code != 201 {
			t.Fatalf("%d", w.Code)
		}
	}
	raw, _ := store.Bytes("r1", "index.m3u8")
	if string(raw) != "two" {
		t.Fatalf("%q", raw)
	}
}

func TestIngestRejectsBadPath(t *testing.T) {
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	// Traversal-shaped ids: a single ".." path component (an encoded slash
	// inside a component is normalised away by the mux; the backend's
	// isPlainComponent is the second line of defence, exercised directly in
	// the storage tests).
	w := do(t, h, "PUT", "/recording-ingest/%2E%2E/index.m3u8", "x", false)
	if w.Code != 400 {
		t.Fatalf("want 400, got %d", w.Code)
	}
}

func TestIngestStoreFailureIs502(t *testing.T) {
	store := storage.NewFakeBackend()
	store.StoreErr = errors.New("bucket down")
	h := (&Ingest{Storage: store}).Handler()
	w := do(t, h, "PUT", "/recording-ingest/r1/seg-00001.ts", "x", false)
	if w.Code != 502 {
		t.Fatalf("%d", w.Code)
	}
}

func TestIngestHealthzNamesListener(t *testing.T) {
	h := (&Ingest{Storage: storage.NewFakeBackend()}).Handler()
	w := do(t, h, "GET", "/healthz", "", false)
	if w.Code != 200 || decode(t, w)["listener"] != "ingest" {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
}

func TestIngestListenerHasNoAPIRoutes(t *testing.T) {
	h := (&Ingest{Storage: storage.NewFakeBackend()}).Handler()
	for _, p := range []string{"/api/state", "/api/recordings", "/whep"} {
		req := httptest.NewRequest("GET", p, nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != 404 && rec.Code != 405 {
			t.Fatalf("%s reachable on ingest listener: %d", p, rec.Code)
		}
	}
}

// fakeIngestRelay stands in for the Pion relay on the WHIP route.
type fakeIngestRelay struct {
	offers   []string
	streams  []string
	closed   []string
	sessions []int64
}

func (f *fakeIngestRelay) HandleIngestOffer(stream, offer, peer string) (string, int64, error) {
	f.offers = append(f.offers, offer)
	f.streams = append(f.streams, stream)
	return "v=0 answer", 7, nil
}
func (f *fakeIngestRelay) CloseIngest(stream string)   { f.closed = append(f.closed, stream) }
func (f *fakeIngestRelay) CloseIngestSession(id int64) { f.sessions = append(f.sessions, id) }

func TestWhipIngestAnswersOffer(t *testing.T) {
	rly := &fakeIngestRelay{}
	h := (&Ingest{Storage: storage.NewFakeBackend(), Relay: rly}).Handler()
	w := do(t, h, "POST", "/whip/ingest", "v=0 offer", false)
	if w.Code != 201 || w.Body.String() != "v=0 answer" {
		t.Fatalf("%d %q", w.Code, w.Body.String())
	}
	if w.Header().Get("Location") != "/whip/ingest/7" || w.Header().Get("Content-Type") != "application/sdp" {
		t.Fatalf("headers: %v", w.Header())
	}
	// Teardown, of the session the Pi was given.
	w = do(t, h, "DELETE", "/whip/ingest/7", "", false)
	if w.Code != 200 || len(rly.sessions) != 1 || rly.sessions[0] != 7 {
		t.Fatalf("%d sessions=%v", w.Code, rly.sessions)
	}
	// Without a stream, the offer is the Pi's own camera.
	if len(rly.streams) != 1 || rly.streams[0] != "pi" {
		t.Fatalf("streams %v", rly.streams)
	}
}

func TestWhipIngestNamesItsStream(t *testing.T) {
	rly := &fakeIngestRelay{}
	h := (&Ingest{Storage: storage.NewFakeBackend(), Relay: rly}).Handler()
	if w := do(t, h, "POST", "/whip/ingest?stream=arm-front", "v=0 offer", false); w.Code != 201 {
		t.Fatalf("%d", w.Code)
	}
	if w := do(t, h, "POST", "/whip/ingest?stream=Arm%2Ffront", "v=0 offer", false); w.Code != 400 {
		t.Fatalf("a malformed stream: %d", w.Code)
	}
	if w := do(t, h, "DELETE", "/whip/ingest?stream=arm-front", "", false); w.Code != 200 {
		t.Fatalf("%d", w.Code)
	}
	if len(rly.streams) != 1 || rly.streams[0] != "arm-front" || len(rly.closed) != 1 || rly.closed[0] != "arm-front" {
		t.Fatalf("streams %v closed %v", rly.streams, rly.closed)
	}
}

func TestWhipIngestWithoutRelayIs503(t *testing.T) {
	h := (&Ingest{Storage: storage.NewFakeBackend()}).Handler()
	w := do(t, h, "POST", "/whip/ingest", "v=0", false)
	if w.Code != 503 {
		t.Fatalf("%d", w.Code)
	}
}

func TestWhipIngestRejectsEmptyOffer(t *testing.T) {
	h := (&Ingest{Storage: storage.NewFakeBackend(), Relay: &fakeIngestRelay{}}).Handler()
	w := do(t, h, "POST", "/whip/ingest", "", false)
	if w.Code != 400 {
		t.Fatalf("%d", w.Code)
	}
}

func TestSnapshotPutStoresIntoBackend(t *testing.T) {
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	w := do(t, h, "PUT", "/snapshot", "jpeg-bytes", false)
	if w.Code != 201 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	data, _, ok := store.ReadSnapshot()
	if !ok || string(data) != "jpeg-bytes" {
		t.Fatalf("stored: %q %v", data, ok)
	}
}

// putSnapshot PUTs a frame with the Pi's declared capture age and returns the
// capture time the backend recorded.
func putSnapshot(t *testing.T, ageHeader string) (time.Time, time.Time) {
	t.Helper()
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	req := httptest.NewRequest("PUT", "/snapshot", strings.NewReader("jpeg-bytes"))
	if ageHeader != "" {
		req.Header.Set("X-Snapshot-Age-Ms", ageHeader)
	}
	w := httptest.NewRecorder()
	before := time.Now()
	h.ServeHTTP(w, req)
	if w.Code != 201 {
		t.Fatalf("%d %s", w.Code, w.Body.String())
	}
	_, capturedAt, ok := store.ReadSnapshot()
	if !ok {
		t.Fatal("nothing stored")
	}
	return capturedAt, before
}

// The whole point of the age header: the stored timestamp is when the CAMERA
// took the frame, so a Pi re-pushing a stale cached frame doesn't reset the
// operator's "Xs ago" label to zero.
func TestSnapshotPutBacksdatesToCaptureTime(t *testing.T) {
	capturedAt, before := putSnapshot(t, "45000")
	age := before.Sub(capturedAt)
	if age < 44*time.Second || age > 46*time.Second {
		t.Fatalf("captured %v before receipt, want ~45s", age)
	}
}

// An older Pi (no header) and a garbage header both degrade to "as fresh as
// its arrival" — never to a rejected frame or a nonsense timestamp.
func TestSnapshotPutWithoutOrWithBadAgeHeaderUsesReceiptTime(t *testing.T) {
	for _, header := range []string{"", "not-a-number", "-500"} {
		capturedAt, before := putSnapshot(t, header)
		if capturedAt.Before(before.Add(-time.Second)) {
			t.Fatalf("header %q: captured_at %v is backdated from %v", header, capturedAt, before)
		}
	}
}

// A wild/overflowing age is clamped, not wrapped into a future timestamp.
func TestSnapshotPutClampsAbsurdAge(t *testing.T) {
	for _, header := range []string{"999999999999", "9223372036854775807"} {
		capturedAt, before := putSnapshot(t, header)
		if age := before.Sub(capturedAt); age < time.Hour-time.Second || age > time.Hour+time.Second {
			t.Fatalf("header %q: age %v, want clamped to 1h", header, age)
		}
	}
}

func TestSnapshotPutRejectsEmptyBody(t *testing.T) {
	store := storage.NewFakeBackend()
	h := (&Ingest{Storage: store}).Handler()
	w := do(t, h, "PUT", "/snapshot", "", false)
	if w.Code != 400 {
		t.Fatalf("want 400, got %d", w.Code)
	}
}

// backendWithoutSnapshot is a storage.Backend that does NOT implement
// storage.MonitorSnapshot, exercising the ingest handler's type-assertion
// fallback (a hypothetical future backend that hasn't added snapshot support).
type backendWithoutSnapshot struct{ storage.Backend }

func TestSnapshotPutWithUnsupportedBackendIs503(t *testing.T) {
	h := (&Ingest{Storage: backendWithoutSnapshot{storage.NewFakeBackend()}}).Handler()
	w := do(t, h, "PUT", "/snapshot", "jpeg-bytes", false)
	if w.Code != 503 {
		t.Fatalf("%d", w.Code)
	}
}

var _ = strings.NewReader // keep strings import if unused by edits
