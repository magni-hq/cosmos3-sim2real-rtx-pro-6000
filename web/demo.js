// Browser side of the live demo: run the sim, stream control frames to the
// model at a fixed rate, and play back what it returns. Frame i out matches frame i in.
import * as THREE from 'three';
import { City, Car, PALETTES, scriptedPose } from './city.js';

const { W, H, FPS } = window.LIVE;  // frame size and control rate, from modal_app/demo.py
// When the browser or the connection stalls, pause the sim instead of sending a
// burst: the server drains a backlog only slowly, so the delay would stay high.
const MAX_AHEAD = Math.round(0.4 * FPS);  // frames sent but not returned yet; normal is about 11 of 40
// The model keeps the style of its first frames. Flat colours there give a photoreal
// start; fading the windows and car parts in afterwards pins the layout down. Full
// detail, or any from the first frame, makes it copy the drawing instead.
const DETAIL = 0.4, FADE = [20, 100];  // strength, first and last frame of the fade
const MAX_ENCODING = 3;  // frames waiting in the video encoder
const STREET = 'The camera glides along a wide asphalt street with white lane markings. '
  + 'Tall brick, concrete and glass buildings with rows of windows and ground-floor shops line both sides. Green leafy trees and street lamps '
  + 'stand along the sidewalks, parked cars line the kerb, and oncoming cars pass on the left. ';
const END = 'Photorealistic, sharp detail, natural colours, realistic materials, stable camera.';
const LOOKS = {
  Afternoon: 'Smooth forward tracking shot through a modern city on a clear late afternoon, filmed above the road at eye level. ' + STREET + 'Warm low sunlight casts long shadows across the road and reflects off windows and car paint. ' + END,
  Rain: 'Heavy rain. Smooth forward tracking shot through a modern city in a downpour under dark grey clouds, filmed above the road at eye level. '
    + 'The camera glides along a wide, soaking wet asphalt street with white lane markings that mirrors headlights, buildings and shop signs, with puddles along the kerb. '
    + 'Tall brick, concrete and glass buildings with rows of lit windows and ground-floor shops line both sides. Green leafy trees and street lamps stand along the wet sidewalks, '
    + 'parked cars line the kerb, and oncoming cars with headlights on pass on the left. The light is flat and cool. ' + END,
  Night: 'Night-time, long after sunset. Smooth forward tracking shot through a dark modern city at night, filmed above the road at eye level. ' + STREET + 'Street lamps, lit windows, neon shop signs and headlights glow against a black sky and reflect off the dark road. ' + END,
  Snow: 'Heavy winter snow. Smooth forward tracking shot through a snow-covered modern city, filmed above the road at eye level. '
    + 'The camera glides along a wide street covered in packed snow with dark tyre tracks. Tall brick, concrete and glass buildings with rows of windows and ground-floor shops line both sides. '
    + 'Snow-covered evergreen trees and street lamps stand along white snowy sidewalks, parked cars with snow on their roofs line the kerb, and oncoming cars pass on the left. '
    + 'Snowflakes fall, and the sky is overcast and white. ' + END,
};
// Depth says nothing about a flat floor, so the prompt must not mention lines or machines there: the model would draw them.
const $ = (id) => document.getElementById(id);
for (const id of ['sim', 'real']) Object.assign($(id), { width: W, height: H });
$('sim').parentElement.parentElement.style.setProperty('--ratio', `${W} / ${H}`);
const simCtx = $('sim').getContext('2d'), realCtx = $('real').getContext('2d');
const ctl = new OffscreenCanvas(W, H), ctlCtx = ctl.getContext('2d', { alpha: false });
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(W, H, false);
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

const keys = new Set();
const DRIVE = { KeyW: 1, KeyA: 1, KeyS: 1, KeyD: 1, ArrowUp: 1, ArrowLeft: 1, ArrowDown: 1, ArrowRight: 1 };
const city = new City(renderer, W, H);
let look = 'Afternoon', session = null, autopilot = true;

addEventListener('keydown', (e) => {
  if (!DRIVE[e.code]) return;
  e.preventDefault();
  keys.add(e.code);
  if (autopilot) setAuto(false);
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());

function setAuto(on) {
  autopilot = on;
  $('auto').setAttribute('aria-pressed', on);
  if (!on && session) { session.car.pose = { ...session.pose }; session.car.speed = 10; }
}
$('auto').onclick = () => { if (autopilot) setAuto(false); else { setAuto(true); start(); } };

for (const name of Object.keys(LOOKS)) {
  const b = document.createElement('button');
  b.textContent = name;
  b.onclick = () => { look = name; start(); };
  $('looks').append(b);
}

function message(text) { $('msg').textContent = text; $('msg').hidden = !text; }

function start() {
  session?.close();
  for (const b of $('looks').children) b.setAttribute('aria-pressed', b.textContent === look);
  session = new Session(look);
}

class Session {
  constructor(look) {
    this.look = look;
    this.car = new Car();
    this.pose = scriptedPose(0);
    this.frame = 0; this.got = 0; this.sentAt = []; this.queue = []; this.arrivals = []; this.lags = [];
    this.trace = [];  // per frame: [arrival (ms), total delay, part of it spent on the server]
    this.live = false; this.closed = false;
    const failed = (e) => { if (!this.closed) { this.close(); message(`Video error: ${e.message}`); } };
    // Not JPEG: canvas.convertToBlob runs at idle priority and can stall for a second.
    this.encoder = new VideoEncoder({
      output: (chunk) => {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        if (!this.closed && this.ws.readyState === 1) this.ws.send(bytes);
      },
      error: failed,
    });
    this.encoder.configure({ codec: 'avc1.42E01F', width: W, height: H, framerate: FPS, bitrate: 6e6,
      latencyMode: 'realtime', hardwareAcceleration: 'prefer-software', avc: { format: 'annexb' } });
    this.decoder = new VideoDecoder({ output: (f) => this.queue.push(f), error: failed });
    this.decoder.configure({ codec: 'avc1.42E01F', optimizeForLatency: true });
    this.draw();
    message('Connecting…');
    const url = new URL('ws', location.href);
    url.protocol = url.protocol.replace('http', 'ws');
    url.search = location.search;
    this.ws = new WebSocket(url);
    this.ws.binaryType = 'arraybuffer';
    this.ws.onopen = () => this.ws.send(JSON.stringify({ prompt: LOOKS[look] }));
    this.ws.onmessage = (e) => (typeof e.data === 'string' ? this.status(JSON.parse(e.data)) : this.receive(e.data));
    this.ws.onclose = () => { if (!this.closed) { this.close(); message('The stream ended. Pick a look to start again.'); } };
  }

  status(m) {
    if (m.type === 'ready') { message(''); this.live = true; this.next = performance.now(); } else message(m.text);
  }

  close() {
    this.closed = true; this.live = false; this.ws.close();
    for (const codec of [this.encoder, this.decoder]) if (codec.state !== 'closed') codec.close();
    this.queue.splice(0).forEach((f) => f.close());
  }

  draw() {
    const t = this.frame / FPS;
    city.setPalette(PALETTES[this.look], DETAIL * Math.min(1, Math.max(0, (this.frame - FADE[0]) / (FADE[1] - FADE[0]))));
    city.update(this.pose, t);
    city.render('seg');
    ctlCtx.drawImage(renderer.domElement, 0, 0);
    city.render('sim');
    simCtx.drawImage(renderer.domElement, 0, 0);
  }

  step() {
    const dt = 1 / FPS;
    if (autopilot) {
      const before = this.pose;
      this.pose = scriptedPose(this.frame / FPS);
      this.kmh = 3.6 * Math.hypot(this.pose.x - before.x, this.pose.z - before.z) / dt;
    } else {
      const on = (...c) => c.some((k) => keys.has(k));
      const input = { throttle: on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown'), steer: on('KeyD', 'ArrowRight') - on('KeyA', 'ArrowLeft') };
      this.pose = { ...this.car.step(input, dt) };
      this.kmh = 3.6 * Math.abs(this.car.speed);
    }
    this.draw();
    this.sentAt.push(performance.now());
    this.frame++;
    const image = new VideoFrame(ctl, { timestamp: Math.round((this.frame - 1) * 1e6 / FPS) });
    this.encoder.encode(image, { keyFrame: this.frame % 60 === 1 });
    image.close();
  }

  receive(data) {
    const i = this.got++, now = performance.now();
    this.arrivals.push(now);
    if (this.arrivals.length > 121) this.arrivals.shift();
    this.lags.push(now - this.sentAt[i]);
    if (this.lags.length > 60) this.lags.shift();
    const head = new DataView(data), key = head.getUint8(0);
    this.trace.push([now, now - this.sentAt[i], head.getUint16(1)]);
    if (this.decoder.state === 'configured')
      this.decoder.decode(new EncodedVideoChunk({ type: key ? 'key' : 'delta', timestamp: i * 1e6 / FPS, data: new Uint8Array(data, 3) }));
  }

  // Called on a timer, not on repaint: a slow display must not slow the model's input.
  pump(now) {
    if (!this.live) return;
    for (let n = 0; n < 2 && now >= this.next && this.frame - this.got < MAX_AHEAD && this.encoder.encodeQueueSize < MAX_ENCODING; n++) {
      this.next = Math.max(this.next + 1000 / FPS, now - 2000 / FPS);
      this.step();
    }
  }

  tick(now) {
    if (!this.live) return;
    // Frames arrive four at a time; play them at an even rate.
    if (this.queue.length && now >= (this.show ?? 0)) {
      while (this.queue.length > 9) this.queue.shift().close();
      const bmp = this.queue.shift();
      realCtx.drawImage(bmp, 0, 0);
      bmp.close();
      const rate = this.queue.length > 5 ? FPS * 1.15 : FPS;
      this.show = Math.max((this.show ?? now) + 1000 / rate, now - 1000 / FPS);
    }
    if (this.got > 8 && now > (this.stat ?? 0)) {
      this.stat = now + 400;
      const a = this.arrivals, l = [...this.lags].sort((x, y) => x - y);
      $('fps').textContent = (1000 * (a.length - 1) / (a.at(-1) - a[0])).toFixed(1);
      $('lat').textContent = Math.round(l[l.length >> 1]);
      $('kmh').textContent = Math.round(this.kmh ?? 0);
    }
  }
}

function loop(now) { session?.tick(now); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
// A worker's timer keeps its pace when the page is busy or in the background.
const clock = new Worker(URL.createObjectURL(new Blob(['setInterval(() => postMessage(0), 8)'])));
clock.onmessage = () => session?.pump(performance.now());
start();
window.demo = { LOOKS, PALETTES, get session() { return session; } };
