// ArmCameras. Load-bearing: no request while the panel is closed or the tab is
// hidden, never two images at once, and an image that is old, or no longer
// comes, does not pass for the present.

import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ArmCameras } from "./ArmCameras";
import { config } from "./config";

type Answer = { status: number; body?: unknown; age?: string };

function response({ status, body, age }: Answer) {
  return {
    ok: status < 300,
    status,
    headers: { get: (h: string) => (h === "X-Image-Age-Ms" ? (age ?? null) : null) },
    json: async () => body,
    blob: async () => new Blob(["jpeg"]),
  };
}

let names: string[];
let image: () => Promise<ReturnType<typeof response>>;
let hidden: boolean;
const asked = () =>
  vi
    .mocked(fetch)
    .mock.calls.map(([url]) => String(url))
    .filter((url) => url.startsWith("/api/arm/cameras/"));

beforeEach(() => {
  vi.useFakeTimers();
  names = ["front", "wrist"];
  image = async () => response({ status: 200, age: "100" });
  hidden = false;
  vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string) =>
      url === "/api/arm/cameras"
        ? Promise.resolve(response({ status: 200, body: { cameras: names } }))
        : image(),
    ),
  );
  let n = 0;
  URL.createObjectURL = vi.fn(() => `blob:${++n}`);
  URL.revokeObjectURL = vi.fn();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function tick(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

async function show() {
  render(<ArmCameras />);
  fireEvent.click(screen.getByRole("button", { name: "Show" }));
  await tick();
}

describe("ArmCameras", () => {
  it("asks for nothing until it is opened, nor after it is closed", async () => {
    render(<ArmCameras />);
    await tick(5000);
    expect(fetch).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Show" }));
    await tick();
    expect(asked()).toEqual(["/api/arm/cameras/front"]);
    fireEvent.click(screen.getByRole("button", { name: "Hide" }));
    await tick(5000);
    expect(asked()).toHaveLength(1);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:1");
  });

  it("shows a new image about every second, and frees the last one", async () => {
    await show();
    expect(screen.getByAltText("Arm camera front").getAttribute("src")).toBe("blob:1");
    expect(screen.getByText("Taken 0 s ago")).toBeTruthy();
    await tick(config.armCameraPollMs);
    expect(screen.getByAltText("Arm camera front").getAttribute("src")).toBe("blob:2");
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:1");
  });

  it("waits for an image before it asks for the next, but not forever", async () => {
    image = () => new Promise(() => {});
    await show();
    await tick(config.armCameraTimeoutMs - 1);
    expect(asked()).toHaveLength(1);
    const signal = vi.mocked(fetch).mock.calls.at(-1)![1]!.signal!;
    expect(signal.aborted).toBe(false);
    await tick(1);
    expect(signal.aborted).toBe(true);
  });

  it("rests while the tab is hidden", async () => {
    await show();
    hidden = true;
    await tick(5000);
    expect(asked()).toHaveLength(1);
    hidden = false;
    document.dispatchEvent(new Event("visibilitychange"));
    await tick();
    expect(asked()).toHaveLength(2);
  });

  it("switches to another camera", async () => {
    await show();
    fireEvent.click(screen.getByRole("button", { name: "wrist" }));
    await tick();
    expect(asked().at(-1)).toBe("/api/arm/cameras/wrist");
    expect(screen.getByAltText("Arm camera wrist")).toBeTruthy();
  });

  it("dims the last image and says why there is no new one, then recovers", async () => {
    await show();
    const good = image;
    image = async () =>
      response({ status: 503, body: { detail: { message: "no recent image" } } });
    await tick(config.armCameraPollMs);
    expect(screen.getByText(/No new image: no recent image/)).toBeTruthy();
    expect(screen.getByAltText("Arm camera front").style.opacity).toBe("0.4");
    image = good;
    await tick(config.armCameraPollMs);
    expect(screen.queryByText(/No new image/)).toBeNull();
    expect(screen.getByAltText("Arm camera front").style.opacity).toBe("1");
  });

  it("flags an image that was old when it came", async () => {
    image = async () => response({ status: 200, age: "9000" });
    await show();
    expect(screen.getByText("Taken 9 s ago")).toBeTruthy();
    expect(screen.getByAltText("Arm camera front").style.opacity).toBe("0.4");
  });

  it("says that there are no cameras", async () => {
    names = [];
    await show();
    expect(screen.getByText("The arm has no cameras.")).toBeTruthy();
    expect(asked()).toHaveLength(0);
  });
});
