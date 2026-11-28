// Self-contained rocrograd notebook links.
//
// A link contains the notebook source and a delta against the pinned rocrograd
// base that ships with this fork. The fragment never leaves the browser, so a
// static host is enough. If the base is modified, only the changed lines travel
// in the link; an unchanged base costs nothing but its content-addressed id.

import { openedDraft } from './edit-model.mjs';
import { projectFiles, projectPath } from './project-files.mjs';
import { sha256 } from './offline-cache.mjs';

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const textLimit = 256 * 1024;
const projectLimit = 16 * 1024 * 1024;
const linkLimit = 60_000;
const hashPattern = /^#r1\.([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)$/;
const hex64 = /^[a-f0-9]{64}$/;

export async function loadBase(fetchImpl = globalThis.fetch) {
  const response = await fetchImpl('./rocrograd-base.json', { cache: 'no-cache' });
  if (!response.ok) throw new Error('The rocrograd base manifest is missing. Run tools/build-rocrograd-base.py.');
  const base = await response.json();
  if (base?.schema !== 1 || typeof base.id !== 'string' || !Array.isArray(base.files)) throw new Error('Malformed rocrograd base manifest.');
  const files = new Map();
  for (const file of base.files) {
    projectPath(file?.path);
    if (typeof file.source !== 'string' || typeof file.sha256 !== 'string' || !hex64.test(file.sha256)) throw new Error('Malformed rocrograd base file.');
    if (await sha256(encoder.encode(file.source)) !== file.sha256) throw new Error(`Rocrograd base file failed its integrity check: ${file.path}`);
    files.set(file.path, { path: file.path, source: file.source, sha256: file.sha256 });
  }
  return { id: base.id, files };
}

function base64url(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64url(value) {
  const padded = value.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - value.length % 4) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function deflate(bytes) {
  if (typeof CompressionStream === 'undefined') throw new Error('This browser cannot compress share links.');
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function inflate(bytes) {
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot open share links.');
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Line-oriented diff. The result is a compact sequence of [at, deleteCount,
// insertedLines] edits, applied in order to a mutable copy of the base lines.
// This is intentionally simple: rocrograd files are small and the compressor
// does the rest.
function linePatch(before, after) {
  const a = before.split('\n'), b = after.split('\n');
  if (a.length * b.length > 4_000_000) return null;
  const rows = a.length + 1, cols = b.length + 1;
  const dp = new Uint32Array(rows * cols);
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      dp[i * cols + j] = a[i] === b[j] ? dp[(i + 1) * cols + j + 1] + 1 : Math.max(dp[(i + 1) * cols + j], dp[i * cols + j + 1]);
    }
  }
  const ops = [];
  let i = 0, j = 0, inserted = 0, deleted = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { i++; j++; continue; }
    const at = i + inserted - deleted;
    if (dp[(i + 1) * cols + j] >= dp[i * cols + j + 1]) { ops.push([at, 1, []]); i++; deleted++; }
    else { ops.push([at, 0, [b[j]]]); j++; inserted++; }
  }
  while (i < a.length) { ops.push([i + inserted - deleted, 1, []]); i++; deleted++; }
  while (j < b.length) { ops.push([i + inserted - deleted, 0, [b[j]]]); j++; inserted++; }
  return ops;
}

function applyLinePatch(source, ops) {
  const lines = source.split('\n');
  for (const op of ops) {
    if (!Array.isArray(op) || op.length !== 3 || !Number.isInteger(op[0]) || !Number.isInteger(op[1]) || op[0] < 0 || op[1] < 0 || !Array.isArray(op[2]) || op[2].some(line => typeof line !== 'string')) throw new Error('Malformed line patch.');
    if (op[0] > lines.length || op[0] + op[1] > lines.length) throw new Error('Line patch points outside the file.');
    lines.splice(op[0], op[1], ...op[2]);
  }
  return lines.join('\n');
}

export async function encodeNotebookLink(capture, base, { href = location.href } = {}) {
  if (capture.document.format !== 'roc' && capture.document.format !== 'markdown') throw new Error('Unsupported notebook format.');
  if (encoder.encode(capture.source).length > textLimit) throw new Error('Notebooks are limited to 256 KiB.');
  const baseFiles = base.files;
  const current = new Map((capture.document.files ?? []).map(file => [file.path, file]));
  const files = [];
  let total = 0;
  for (const file of current.values()) {
    projectPath(file.path);
    total += encoder.encode(file.source).length;
    if (total > projectLimit) throw new Error('Project sources exceed the 16 MiB limit.');
    const known = baseFiles.get(file.path);
    if (known && known.source === file.source) continue;
    const digest = await sha256(encoder.encode(file.source));
    if (known) {
      const ops = linePatch(known.source, file.source);
      const delta = ops && JSON.stringify(ops).length <= file.source.length * 1.5 ? { path: file.path, ops } : null;
      if (delta) { files.push({ ...delta, sha256: digest }); continue; }
    }
    files.push({ path: file.path, full: file.source, sha256: digest });
  }
  // Base files are part of every application, even when a notebook does not
  // list them as editable project files. Omitted base files stay unchanged;
  // a link never implicitly deletes one.
  const payload = {
    v: 1,
    base: base.id,
    title: capture.document.title,
    format: capture.document.format,
    preamble: capture.document.preamble ?? '',
    metadata: capture.document.metadata ?? '',
    source: capture.source,
    sourceSha256: await sha256(encoder.encode(capture.source)),
    files,
  };
  const encoded = base64url(await deflate(encoder.encode(JSON.stringify(payload))));
  const url = new URL(href);
  url.hash = `r1.${base.id}.${encoded}`;
  if (url.href.length > linkLimit) throw new Error(`This notebook makes a ${url.href.length.toLocaleString()}-character link. Use a bundle or shorten the notebook.`);
  return url.href;
}

export function readNotebookLinkHash(hash = location.hash) {
  const match = hashPattern.exec(hash);
  return match ? { base: match[1], payload: match[2] } : null;
}

export async function decodeNotebookLink(hash, base) {
  const parsed = readNotebookLinkHash(hash);
  if (!parsed) throw new Error('This is not a rocrograd notebook link.');
  if (parsed.base !== base.id) throw new Error(`This link needs rocrograd base ${parsed.base}; this app ships ${base.id}. Rebuild or check out the matching base.`);
  let payload;
  try { payload = JSON.parse(decoder.decode(await inflate(fromBase64url(parsed.payload)))); }
  catch { throw new Error('This share link is corrupt or was truncated.'); }
  if (payload?.v !== 1 || payload.base !== base.id || typeof payload.source !== 'string' || typeof payload.title !== 'string' || !['roc', 'markdown'].includes(payload.format) || !Array.isArray(payload.files)) throw new Error('Unsupported share link payload.');
  if (encoder.encode(payload.source).length > textLimit) throw new Error('Notebook exceeds the 256 KiB limit.');
  if (await sha256(encoder.encode(payload.source)) !== payload.sourceSha256) throw new Error('Notebook source failed its integrity check.');
  const files = new Map([...base.files].map(([path, file]) => [path, file.source]));
  for (const delta of payload.files) {
    if (typeof delta?.path !== 'string') throw new Error('Malformed file delta.');
    projectPath(delta.path);
    if (delta.deleted) { files.delete(delta.path); continue; }
    if (typeof delta.full === 'string') { files.set(delta.path, delta.full); continue; }
    if (!Array.isArray(delta.ops) || !files.has(delta.path)) throw new Error(`This link patches a base file that is not present: ${delta.path}`);
    files.set(delta.path, applyLinePatch(files.get(delta.path), delta.ops));
  }
  for (const delta of payload.files) {
    if (delta.deleted || typeof delta.sha256 !== 'string' || !files.has(delta.path)) continue;
    if (await sha256(encoder.encode(files.get(delta.path))) !== delta.sha256) throw new Error(`Patched file failed its integrity check: ${delta.path}`);
  }
  const record = openedDraft(payload.source, payload.format === 'markdown' ? 'notebook.md' : 'notebook.roc');
  record.title = payload.title.slice(0, 120) || 'rocrograd notebook';
  record.preamble = typeof payload.preamble === 'string' ? payload.preamble : record.preamble;
  record.metadata = typeof payload.metadata === 'string' ? payload.metadata : '';
  record.files = projectFiles([...files].map(([path, source]) => ({ path, source })));
  record.autoRun = false;
  return record;
}
