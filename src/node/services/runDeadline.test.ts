import { describe, expect, it } from "bun:test";
import { parseRunDeadline, runObservationEnd } from "./runDeadline";

describe("run deadlines", () => {
  const hard = 2_000_000;

  it.each([
    [1_800_000, 120_000],
    [300_000, 30_000],
    [80_000, 15_000],
    [20_001, 10_000],
    [1, 0],
  ])("reserves the right share of a %ims budget", (budget, reserve) => {
    expect(parseRunDeadline(String(hard), String(budget), undefined, hard - budget)).toEqual({
      hardDeadlineAtMs: hard,
      workDeadlineAtMs: hard - reserve,
    });
  });

  it.each(["0", "99"])("allows an explicit reserve of %s ms", (reserve) => {
    expect(parseRunDeadline(String(hard), "100", reserve, hard - 100)?.workDeadlineAtMs).toBe(
      hard - Number(reserve)
    );
  });

  it.each([
    [String(hard), undefined, undefined],
    [undefined, "100", undefined],
    [undefined, undefined, "0"],
    ["Infinity", "100", undefined],
    ["9007199254740992", "100", undefined],
    [String(hard), "0", undefined],
    [String(hard), "1e3", undefined],
    [String(hard), "100", "-1"],
    [String(hard), "100", "1.5"],
    [String(hard), "100", "100"],
  ])("rejects an invalid envelope (%s, %s) or reserve %s", (deadline, budget, reserve) => {
    expect(() => parseRunDeadline(deadline, budget, reserve, hard - 1)).toThrow();
  });

  it("is opt-in and rejects admission at the cutoff", () => {
    expect(parseRunDeadline(undefined, undefined, undefined, hard)).toBeUndefined();
    expect(() => parseRunDeadline(String(hard), "100", undefined, hard)).toThrow("expired");
  });

  it("clamps observation to the request, phase cap and remaining time", () => {
    const deadline = { hardDeadlineAtMs: hard, workDeadlineAtMs: hard - 15_000 };
    const work = deadline.workDeadlineAtMs;
    expect(runObservationEnd(deadline, work - 100_000, 80, "foreground")).toBe(work - 99_920);
    expect(runObservationEnd(deadline, work - 100_000, 300_000, "foreground")).toBe(work - 70_000);
    expect(runObservationEnd(deadline, work - 100_000, 600_000, "reattach")).toBe(work - 40_000);
    expect(runObservationEnd(deadline, work - 49.75, 60_000, "foreground")).toBe(work);
    expect(runObservationEnd(deadline, work - 49.75, 60_000, "reattach")).toBe(work);
    expect(runObservationEnd(deadline, work, 60_000, "reattach")).toBe(work);
    expect(runObservationEnd(deadline, work, 60_000, "foreground")).toBe(work + 2_000);
    expect(runObservationEnd(deadline, work, 25, "foreground")).toBe(work + 25);
    expect(runObservationEnd(deadline, hard - 12.5, 60_000, "foreground")).toBe(hard);
    expect(runObservationEnd(deadline, hard, 60_000, "foreground")).toBe(hard);
    expect(runObservationEnd(deadline, hard + 1, 60_000, "reattach")).toBe(hard + 1);
  });
});
