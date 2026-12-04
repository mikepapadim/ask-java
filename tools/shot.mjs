// Screenshots the running app with headless Chrome, after asking it a question: the README's picture, and a check that
// the page works (it prints the console errors and exits 1 if there were any).
//   node tools/shot.mjs [question] [out.png] [url]        (SHOT_WIDTH=390 for a phone-width page)
// Needs Node 22+ (built-in WebSocket) and google-chrome (or CHROME=/path/to/chrome).
import {spawn} from 'node:child_process';
import {mkdtempSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

const question = process.argv[2] ?? 'How do I call a C function from Java without JNI?';
const out = process.argv[3] ?? 'docs/ask-java.png';
const url = process.argv[4] ?? 'http://localhost:8080/';
const width = Number(process.env.SHOT_WIDTH ?? 1440);
const port = 9300 + Math.floor(Math.random() * 600);
const profile = mkdtempSync(join(tmpdir(), 'ask-shot-'));
const chrome = spawn(process.env.CHROME ?? 'google-chrome', ['--headless=new', `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, `--window-size=${width},1000`, '--hide-scrollbars', '--force-device-scale-factor=2', 'about:blank'],
  {stdio: 'ignore'});
const sleep = ms => new Promise(r => setTimeout(r, ms));

let ws, id = 0;
const pending = new Map(), errors = [];
const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({id: i, method, params})); });
const evaluate = async expr => (await send('Runtime.evaluate', {expression: expr, returnByValue: true, awaitPromise: true})).result?.result?.value;

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t => t.type === 'page'); } catch { await sleep(200); }
  }
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
    if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map(a => a.value ?? a.description).join(' '));
    if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error') errors.push(d.params.entry.text + ' ' + (d.params.entry.url ?? ''));
  };
  await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width, height: 1000, deviceScaleFactor: 2, mobile: width < 700});
  await send('Page.navigate', {url});
  await sleep(2500);
  await evaluate(`document.getElementById('q').value = ${JSON.stringify(question)}; document.getElementById('go').click(); true`);
  const t0 = Date.now();
  while (Date.now() - t0 < 240_000) {
    if (await evaluate(`document.getElementById('foot').textContent.length > 0 || /failed/.test(document.getElementById('answer').textContent)`)) break;
    await sleep(500);
  }
  await sleep(3000);   // the map's animation and a few more telemetry samples
  const h = await evaluate('document.documentElement.scrollHeight');
  const sw = await evaluate('document.documentElement.scrollWidth');
  if (sw > width) errors.push(`the page is ${sw} px wide at a ${width} px viewport (horizontal scroll)`);
  const shot = await send('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true, clip: {x: 0, y: 0, width, height: h, scale: 1}});
  writeFileSync(out, Buffer.from(shot.result.data, 'base64'));
  console.log(`wrote ${out} (${width} x ${h} CSS px) after ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  console.log(errors.length ? `console errors:\n  ${errors.join('\n  ')}` : 'console errors: 0');
  process.exitCode = errors.length ? 1 : 0;
} finally {
  ws?.close(); chrome.kill(); await sleep(300); rmSync(profile, {recursive: true, force: true});
}
