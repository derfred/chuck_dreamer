package relay

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"
)

type fakeLifecycle struct {
	mu          sync.Mutex
	activates   int
	deactivates int
	live        bool
	comesUp     bool
}

func (f *fakeLifecycle) activate() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.activates++
	return nil
}

func (f *fakeLifecycle) deactivate() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.deactivates++
	return nil
}

func (f *fakeLifecycle) ingestLive() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.live
}

func (f *fakeLifecycle) waitIngest(ctx context.Context) bool {
	f.mu.Lock()
	up := f.comesUp
	f.mu.Unlock()
	if up {
		return true
	}
	<-ctx.Done()
	return false
}

func (f *fakeLifecycle) counts() (int, int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.activates, f.deactivates
}

func newController(f *fakeLifecycle, gateOK bool, reason string) *Controller {
	return &Controller{
		Gate:              func() (bool, string) { return gateOK, reason },
		Activate:          f.activate,
		Deactivate:        f.deactivate,
		IngestLive:        f.ingestLive,
		WaitIngest:        f.waitIngest,
		ActivationTimeout: 30 * time.Millisecond,
		IdleTimeout:       25 * time.Millisecond,
	}
}

func TestControllerGateReject(t *testing.T) {
	f := &fakeLifecycle{}
	c := newController(f, false, "Pi unreachable")
	err := c.ViewerJoining(context.Background())
	gate, ok := err.(*GateRejectedError)
	if !ok || gate.Reason != "Pi unreachable" {
		t.Fatalf("err: %v", err)
	}
	if a, _ := f.counts(); a != 0 {
		t.Fatal("gate reject must not activate")
	}
}

func TestControllerSkipsActivationWhenLive(t *testing.T) {
	f := &fakeLifecycle{live: true}
	c := newController(f, true, "")
	if err := c.ViewerJoining(context.Background()); err != nil {
		t.Fatal(err)
	}
	if a, _ := f.counts(); a != 0 {
		t.Fatalf("activated: %d", a)
	}
}

func TestControllerActivatesFirstViewer(t *testing.T) {
	f := &fakeLifecycle{comesUp: true}
	c := newController(f, true, "")
	if err := c.ViewerJoining(context.Background()); err != nil {
		t.Fatal(err)
	}
	if a, _ := f.counts(); a != 1 {
		t.Fatalf("activated: %d", a)
	}
}

func TestControllerActivationTimeout(t *testing.T) {
	f := &fakeLifecycle{comesUp: false}
	c := newController(f, true, "")
	start := time.Now()
	err := c.ViewerJoining(context.Background())
	if err == nil || time.Since(start) < 25*time.Millisecond {
		t.Fatalf("err=%v elapsed=%s", err, time.Since(start))
	}
}

func TestControllerIdleTimeoutDeactivates(t *testing.T) {
	f := &fakeLifecycle{}
	c := newController(f, true, "")
	c.ViewerCountChanged(0)
	time.Sleep(60 * time.Millisecond)
	if _, d := f.counts(); d != 1 {
		t.Fatalf("deactivates: %d", d)
	}
}

func TestControllerViewerWithinIdleWindowCancelsDeactivate(t *testing.T) {
	f := &fakeLifecycle{live: true}
	c := newController(f, true, "")
	c.ViewerCountChanged(0)
	time.Sleep(5 * time.Millisecond)
	// A reconnecting viewer within the window must debounce the teardown
	// (§7.11: the Pi pipeline doesn't thrash).
	if err := c.ViewerJoining(context.Background()); err != nil {
		t.Fatal(err)
	}
	time.Sleep(60 * time.Millisecond)
	if _, d := f.counts(); d != 0 {
		t.Fatalf("deactivated despite rejoin: %d", d)
	}
}

func TestControllerNonZeroCountCancelsIdleTimer(t *testing.T) {
	f := &fakeLifecycle{}
	c := newController(f, true, "")
	c.ViewerCountChanged(0)
	time.Sleep(5 * time.Millisecond)
	c.ViewerCountChanged(1)
	time.Sleep(60 * time.Millisecond)
	if _, d := f.counts(); d != 0 {
		t.Fatalf("deactivated despite viewer: %d", d)
	}
}

func TestControllerRepeatedZeroDoesNotStackTimers(t *testing.T) {
	f := &fakeLifecycle{}
	c := newController(f, true, "")
	c.ViewerCountChanged(0)
	c.ViewerCountChanged(0)
	c.ViewerCountChanged(0)
	time.Sleep(60 * time.Millisecond)
	if _, d := f.counts(); d != 1 {
		t.Fatalf("deactivates: %d (timers stacked?)", d)
	}
}

// TestEachStreamIdlesOutOnItsOwn: the last viewer of the arm's camera leaving
// deactivates the arm's stream, not the Pi's, which still has viewers.
func TestEachStreamIdlesOutOnItsOwn(t *testing.T) {
	lifecycles := map[string]*fakeLifecycle{}
	cs := &Controllers{New: func(stream string) *Controller {
		f := &fakeLifecycle{}
		lifecycles[stream] = f
		return &Controller{
			Stream:      stream,
			Activate:    f.activate,
			Deactivate:  f.deactivate,
			IngestLive:  f.ingestLive,
			WaitIngest:  f.waitIngest,
			IdleTimeout: 10 * time.Millisecond,
		}
	}}
	pi, _ := cs.For("pi")
	again, _ := cs.For("pi")
	if pi != again {
		t.Fatal("a stream has one controller")
	}
	cs.ViewerCountChanged("pi", 1)
	cs.ViewerCountChanged("arm-front", 1)
	cs.ViewerCountChanged("arm-front", 0)
	time.Sleep(50 * time.Millisecond)
	deactivated := func(stream string) int {
		f := lifecycles[stream]
		f.mu.Lock()
		defer f.mu.Unlock()
		return f.deactivates
	}
	if deactivated("arm-front") != 1 || deactivated("pi") != 0 {
		t.Fatalf("deactivated arm=%d pi=%d", deactivated("arm-front"), deactivated("pi"))
	}
	for i := len(lifecycles); i < MaxStreams; i++ {
		if _, err := cs.For(fmt.Sprintf("arm-%d", i)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := cs.For("arm-one-too-many"); err != ErrTooManyStreams {
		t.Fatalf("err %v", err)
	}
}
