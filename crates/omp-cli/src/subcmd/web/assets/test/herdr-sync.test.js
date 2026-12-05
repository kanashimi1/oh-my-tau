"use strict";

// Herdr sync: every agent the UI starts, new or resumed, asks the hub for a
// Herdr pane unless the user opted out, and a hub that cannot open one for
// this client still starts the session.

const assert = require("node:assert/strict");
const { test } = require("node:test");

const UTIL = require.resolve("../util.js");

// A fresh util.js with the given localStorage content and a scripted hub.
// refusePane: 403 "Opening Herdr requires a local JSON request" to every
// request carrying openHerdr: true (the hub answers before spawning).
function boot({ stored = {}, desktop = null, refusePane = false, paneError = null, failWith = null } = {}) {
  const calls = [];
  const toasts = [];
  global.localStorage = {
    getItem: (k) => (k in stored ? stored[k] : null),
    setItem: (k, v) => { stored[k] = String(v); },
  };
  global.window = { OMP: {} };
  global.fetch = async (path, init = {}) => {
    const body = init.body ? JSON.parse(init.body) : undefined;
    calls.push({ path, method: init.method, body });
    const json = (code, value) => ({ ok: code < 400, status: code, statusText: "", text: async () => JSON.stringify(value) });
    if (failWith) return json(500, { error: failWith });
    if (body?.openHerdr === true && refusePane) return json(403, { error: "Opening Herdr requires a local JSON request" });
    const pane = body?.openHerdr ? { herdrPane: paneError ? undefined : "w1:p9", herdrError: paneError || undefined } : {};
    return json(200, { id: "agent-" + calls.length, ...pane });
  };
  delete require.cache[UTIL];
  require(UTIL);
  const OMP = global.window.OMP;
  OMP.desktop = desktop;
  OMP.toast = (message, type) => toasts.push({ message, type });
  return { OMP, calls, toasts, stored };
}

test("a new or resumed session gets a Herdr pane by default", async () => {
  const { OMP, calls } = boot();
  const agent = await OMP.createSession({ resume: "/sessions/s.jsonl" });
  assert.equal(agent.herdrPane, "w1:p9");
  assert.deepEqual(calls, [{ path: "/api/agents", method: "POST", body: { resume: "/sessions/s.jsonl", openHerdr: true } }]);
});

test("the Settings switch turns the pane off and on again", async () => {
  const { OMP, calls, stored } = boot();
  OMP.setHerdrSync(false);
  assert.equal(stored["omp-herdr-sync"], "off");
  await OMP.createSession({ resume: "/sessions/s.jsonl" });
  await OMP.createSession();
  assert.deepEqual(calls.map((c) => c.body), [{ resume: "/sessions/s.jsonl" }, {}]);
  OMP.setHerdrSync(true);
  await OMP.createSession();
  assert.deepEqual(calls[2].body, { openHerdr: true });
});

test("a hub that refuses the pane for a non-local client still starts the session", async () => {
  const { OMP, calls, toasts } = boot({ refusePane: true });
  const agent = await OMP.createSession({ resume: "/sessions/s.jsonl" });
  assert.equal(agent.id, "agent-2");
  assert.equal(agent.herdrPane, undefined);
  assert.deepEqual(calls.map((c) => c.body), [{ resume: "/sessions/s.jsonl", openHerdr: true }, { resume: "/sessions/s.jsonl" }]);
  assert.equal(toasts.length, 1);
  assert.match(toasts[0].message, /local connection/);
});

test("a failure of the session itself is not retried", async () => {
  const { OMP, calls, toasts } = boot({ failWith: "not a directory: /nope" });
  await assert.rejects(OMP.createSession({ cwd: "/nope" }), /not a directory/);
  assert.equal(calls.length, 1);
  assert.deepEqual(toasts, []);
});

test("a pane the hub could not open is reported; the session is kept", async () => {
  const { OMP, toasts } = boot({ paneError: "Herdr is only available on the local Tau service" });
  const agent = await OMP.createSession();
  assert.equal(agent.id, "agent-1");
  assert.equal(toasts.length, 1);
  assert.match(toasts[0].message, /Herdr is only available on the local Tau service/);
});

test("Desktop keeps its pane even with the switch off", async () => {
  const { OMP, calls } = boot({ stored: { "omp-herdr-sync": "off" }, desktop: { available: true } });
  await OMP.createSession();
  assert.deepEqual(calls[0].body, { openHerdr: true });
});