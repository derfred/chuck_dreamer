// Read-only arm safety panel: the chuck_dreamer runtime's control mode, fault
// flags and the workspace breach behind a latched e-stop.
//
// The data rides inside /api/state's `jetson` pass-through (the Jetson's own
// GET /state, served by the runtime's `status_server`), which stays opaque to
// the StateResponse schema. So the `arm` block is validated HERE, against the
// generated ArmState schema: a Jetson that sends no `arm` (the J3.1 contract
// predates it) or an off-contract one renders "Arm state unknown" rather than
// failing the whole state poll.
//
// Display only: no release / e-stop actions live here.

import type { ArmMode, ArmState, StateResponse } from "../../shared/schemas";
import { ArmStateSchema } from "./generated/validators";

const MODE_STYLE: Record<ArmMode, { color: string; level: "ok" | "warn" | "danger" }> = {
  normal: { color: "#2a7", level: "ok" },
  braking: { color: "#cc7000", level: "warn" },
  braked: { color: "#cc7000", level: "warn" },
  estop: { color: "#b22222", level: "danger" },
  limp: { color: "#cc7000", level: "warn" },
  returning: { color: "#cc7000", level: "warn" },
};

// The validated `arm` block of the Jetson pass-through, or null when absent or
// off-contract.
export function armStateOf(jetson: StateResponse["jetson"] | undefined): ArmState | null {
  if (!jetson || typeof jetson !== "object" || !("arm" in jetson)) return null;
  const parsed = ArmStateSchema.safeParse(jetson.arm);
  return parsed.success ? (parsed.data as ArmState) : null;
}

export function ArmStatus({ jetson }: { jetson: StateResponse["jetson"] | undefined }) {
  const arm = armStateOf(jetson);
  return (
    <section style={{ marginTop: 16 }} aria-label="Arm state">
      <h2 style={{ fontSize: 16 }}>Arm</h2>
      {arm === null ? (
        <div style={{ color: "#666", fontSize: 13 }}>Arm state unknown</div>
      ) : (
        <ArmDetails arm={arm} />
      )}
    </section>
  );
}

function ArmDetails({ arm }: { arm: ArmState }) {
  const style = MODE_STYLE[arm.mode];
  const faults = arm.faults ?? [];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "center" }}>
        <span
          aria-label="arm mode"
          data-level={style.level}
          title={`control mode: ${arm.mode}`}
          style={{
            fontSize: 14,
            fontWeight: 700,
            padding: "3px 10px",
            borderRadius: 10,
            color: "#fff",
            background: style.color,
            letterSpacing: 0.5,
          }}
        >
          {arm.mode.toUpperCase()}
        </span>
        <span style={{ fontSize: 13, color: faults.length ? "#b22222" : "#666" }}>
          {faults.length ? `Faults: ${faults.join(", ")}` : "No faults"}
        </span>
      </div>
      {arm.breach && (
        <div
          role="alert"
          style={{ fontSize: 13, background: "#fbe3e3", padding: "4px 8px", borderRadius: 4 }}
        >
          <strong>
            Workspace breach: outside by {(arm.breach.outside_by_m * 1000).toFixed(1)} mm
          </strong>
          <div style={{ color: "#555" }}>
            The arm must be back inside the workspace box before the e-stop can be released.
          </div>
        </div>
      )}
    </div>
  );
}
