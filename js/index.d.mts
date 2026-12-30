export declare class Unsupported extends Error {}
export declare class Mismatch extends Error {}
export declare class AbiError extends Error {}
declare const owner: unique symbol;
export interface Prepared {
  readonly [owner]: true;
  readonly length: number;
  dispose(): void;
}
export type Input = readonly number[] | Float64Array;
export type Vector = Input | Prepared;
export interface WasmBridge {
  prepare(values: Input): Prepared;
  packed(name: string, ...args: (Vector | number)[]): Float64Array;
  dispose(): void;
}
export interface Policy {
  mode?: "strict" | "hybrid" | "audit";
  rtol?: number;
  atol?: number;
}
type HostArgs<A extends unknown[]> = {
  [I in keyof A]: Exclude<A[I], Prepared>;
};
export interface Options<T extends WasmBridge> extends Policy {
  references?: {
    [K in Exclude<keyof T, keyof WasmBridge>]?: T[K] extends (
      ...args: infer A
    ) => infer R
      ? (...args: HostArgs<A>) => R
      : never;
  };
}
export declare function dispatch<T>(
  kernel: () => T,
  reference?: () => T,
  options?: Policy & { name?: string },
): T;
