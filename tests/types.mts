import { createNanuQuant } from "@orloworks/blood-bridge/nanuquant";
import { createStats } from "@orloworks/blood-bridge/stats";
import { createDot } from "@orloworks/blood-bridge/dot";
import { dispatch } from "@orloworks/blood-bridge";
declare const mod: WebAssembly.Module;
const s = createStats(mod, {
  mode: "audit",
  references: {
    variance(x) {
      return x[0];
    },
  },
});
const p = s.prepare([1, 2, 3]);
const v: number = s.variance(p);
const f: Float64Array = s.rolling(p, 2);
const n: number = s.describe(p).variance;
const q: number = s.normalCdf(1);
const value: number = createDot(mod).product([1], new Float64Array([1]));
const report = createNanuQuant(mod).report24([0.1, 0.2, -0.02, 0.3]);
const result: number = dispatch(
  () => report.sharpe,
  () => 0,
  { mode: "hybrid" },
);
// @ts-expect-error Invalid method for this contract
s.report24(p);
// @ts-expect-error Wrong argument type
s.rolling([1, 2], "2");
// @ts-expect-error Unknown report key
report.someMetric;
// @ts-expect-error A reference must return the method's type
createStats(mod, { references: { variance: () => "0" } });
p.dispose();
s.dispose();
const kernel = createNanuQuant(mod);
const packed: Float64Array = kernel.metrics([1,2],2,0,{capacity:5,length:5}).values;
const status: number = kernel.compute([1,2],[],135,252,0,0,{capacity:10,rowWidth:1}).status;
// @ts-expect-error Width and length are mutually exclusive
kernel.metrics([1],1,0,{capacity:5,rowWidth:1,length:5});

import { createBML } from "@orloworks/blood-bridge/bml";
const bml = createBML(mod);
const train = bml.prepare([1, 2, 3]);
const predictions: Float64Array = bml.ridgePredict([4], 1, train, [2, 4, 6], 1);
const product: Float64Array = bml.matmul(train, [2], 1);
const quartile: number = bml.describe(train, 0).q1;
// @ts-expect-error Matrix products require the shared dimension
bml.matmul(train, [2]);
bml.dispose();
