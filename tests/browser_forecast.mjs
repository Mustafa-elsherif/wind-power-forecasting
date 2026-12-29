import { readFileSync } from "node:fs";
import { forecast } from "../web/model.js";

const model = JSON.parse(readFileSync(new URL("../web/model.json", import.meta.url)));
const cases = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(cases.map((c) => forecast(model, c))));
