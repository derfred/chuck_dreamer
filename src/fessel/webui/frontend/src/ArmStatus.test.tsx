// ArmStatus: the read-only arm safety panel fed by the `arm` block inside the
// opaque `jetson` pass-through. Load-bearing: the mode badge's severity, fault
// flags, the breach distance + release hint, and degrading to "unknown" (never
// throwing) when the block is absent or off-contract.

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ArmStatus, armStateOf } from "./ArmStatus";

function badge() {
  return screen.getByLabelText("arm mode");
}

describe("ArmStatus", () => {
  it("shows NORMAL as ok with no faults", () => {
    render(
      <ArmStatus jetson={{ state: "active", arm: { mode: "normal", faults: [], breach: null } }} />,
    );
    expect(badge().textContent).toBe("NORMAL");
    expect(badge().dataset.level).toBe("ok");
    expect(screen.getByText("No faults")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it.each(["braking", "braked", "limp", "returning"])("shows %s as a warning", (mode) => {
    render(<ArmStatus jetson={{ state: "paused", arm: { mode } }} />);
    expect(badge().textContent).toBe(mode.toUpperCase());
    expect(badge().dataset.level).toBe("warn");
  });

  it("shows an ESTOP breach with its distance in mm and the release hint", () => {
    render(
      <ArmStatus
        jetson={{
          state: "stopped",
          arm: {
            mode: "estop",
            faults: ["OVER_TEMP", "UNDER_VOLT"],
            breach: { ee_pos: [0.1, 0.2, 0.3], outside_by_m: 0.0314, tick: 7, t_wall: 1 },
            ticks: 9,
          },
        }}
      />,
    );
    expect(badge().textContent).toBe("ESTOP");
    expect(badge().dataset.level).toBe("danger");
    expect(screen.getByText("Faults: OVER_TEMP, UNDER_VOLT")).toBeTruthy();
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toContain("Workspace breach: outside by 31.4 mm");
    expect(alert.textContent).toContain("back inside the workspace box");
  });

  it.each([
    ["no jetson", null],
    ["a J3.1 jetson without arm", { state: "active", home: true }],
    ["an off-contract arm", { state: "active", arm: { mode: "flying" } }],
  ])("shows arm state unknown for %s", (_label, jetson) => {
    render(<ArmStatus jetson={jetson} />);
    expect(screen.getByText("Arm state unknown")).toBeTruthy();
    expect(screen.queryByLabelText("arm mode")).toBeNull();
  });

  it("armStateOf fills the schema defaults", () => {
    expect(armStateOf({ arm: { mode: "normal" } })).toEqual({
      mode: "normal",
      breach: null,
      ticks: null,
    });
  });
});
