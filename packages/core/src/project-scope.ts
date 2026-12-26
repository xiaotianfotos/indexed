import { randomUUID } from "node:crypto";
import { MAX_OPERATION_TIMEOUT_MS, operationError, throwIfAborted, type OperationOptions, type OperationScope } from "@indexed/clients/operation";

export type ProjectScope = Pick<OperationScope, "signal" | "requestID" | "remainingMS">;

/** Analysis is an offline folder job. The entire job shares an ID and a monotonic
 * deadline. Individual inference requests still have the normal API ceiling. */
export async function withScan<T>(options: OperationOptions, work: (scope: ProjectScope) => Promise<T>) {
  const budget = options.timeoutMs ?? 12 * 60 * 60 * 1000;
  if (!Number.isSafeInteger(budget) || budget < 1 || budget > 86400000) throw new Error("Invalid scan deadline");
  throwIfAborted(options.signal);
  const deadline = performance.now() + budget;
  const ctrl = new AbortController();
  const abort = () => ctrl.abort(options.signal?.reason ?? operationError());
  const timer = setTimeout(() => ctrl.abort(operationError(true)), budget);
  options.signal?.addEventListener("abort", abort, { once: true });
  const scope: ProjectScope = {
    signal: ctrl.signal, requestID: randomUUID(),
    get remainingMS() {
      throwIfAborted(options.signal);
      if (performance.now() >= deadline) ctrl.abort(operationError(true));
      throwIfAborted(ctrl.signal);
      return Math.min(MAX_OPERATION_TIMEOUT_MS, Math.max(1, Math.ceil(deadline - performance.now())));
    },
  };
  try {
    void scope.remainingMS;
    return await work(scope);
  } finally {
    options.signal?.removeEventListener("abort", abort);
    clearTimeout(timer);
    ctrl.abort(operationError());
  }
}
