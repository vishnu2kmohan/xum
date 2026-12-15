import {
  RUN_BASH_OBSERVATION_MS,
  RUN_MAX_VERIFICATION_RESERVE_MS,
  RUN_MIN_VERIFICATION_RESERVE_MS,
  RUN_REATTACH_OBSERVATION_MS,
  RUN_RESERVE_BASH_OBSERVATION_MS,
} from "@/common/constants/toolLimits";

export interface RunDeadline {
  readonly hardDeadlineAtMs: number;
  readonly workDeadlineAtMs: number;
}

function parseInteger(value: string | undefined, name: string, minimum: number): number {
  const parsed = Number(value);
  if (value == null || !/^\d+$/.test(value) || !Number.isSafeInteger(parsed) || parsed < minimum) {
    throw new Error(`Invalid ${name}: expected a safe integer of at least ${minimum}`);
  }
  return parsed;
}

export function parseRunDeadline(
  deadline: string | undefined,
  budget: string | undefined,
  verificationReserve: string | undefined,
  nowMs: number
): RunDeadline | undefined {
  if (deadline === undefined && budget === undefined) {
    if (verificationReserve !== undefined) {
      throw new Error("--verification-reserve-ms requires a run deadline");
    }
    return undefined;
  }
  const hardDeadlineAtMs = parseInteger(deadline, "XUM_RUN_DEADLINE_AT_MS", 1);
  const budgetMs = parseInteger(budget, "XUM_RUN_BUDGET_MS", 1);
  const reserveMs =
    verificationReserve === undefined
      ? Math.min(
          Math.floor(budgetMs / 2),
          Math.min(
            RUN_MAX_VERIFICATION_RESERVE_MS,
            Math.max(RUN_MIN_VERIFICATION_RESERVE_MS, Math.floor(budgetMs / 10))
          )
        )
      : parseInteger(verificationReserve, "--verification-reserve-ms", 0);
  if (reserveMs >= budgetMs) {
    throw new Error("--verification-reserve-ms must be smaller than the run budget");
  }
  if (nowMs >= hardDeadlineAtMs) {
    throw new Error("Run deadline has expired");
  }
  return Object.freeze({ hardDeadlineAtMs, workDeadlineAtMs: hardDeadlineAtMs - reserveMs });
}

export function runObservationEnd(
  deadline: RunDeadline,
  nowMs: number,
  requestedMs: number,
  kind: "foreground" | "reattach"
): number {
  if (nowMs >= deadline.workDeadlineAtMs) {
    if (kind === "reattach" || nowMs >= deadline.hardDeadlineAtMs) return nowMs;
    return Math.min(
      deadline.hardDeadlineAtMs,
      nowMs + Math.min(requestedMs, RUN_RESERVE_BASH_OBSERVATION_MS)
    );
  }
  const cap = kind === "foreground" ? RUN_BASH_OBSERVATION_MS : RUN_REATTACH_OBSERVATION_MS;
  return Math.min(deadline.workDeadlineAtMs, nowMs + Math.min(requestedMs, cap));
}

export const RUN_REATTACH_ADVICE =
  "Continue independent work. Await once when you need new output or completion. In the verification reserve, reattachment only takes a snapshot; use that time to check and wrap up.";
