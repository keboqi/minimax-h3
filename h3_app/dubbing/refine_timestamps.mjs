// Small file / resident NDJSON protocol around the official SDK; all inference stays in the native runtime.
import fs from 'node:fs';
import os from 'node:os';
import readline from 'node:readline';
import {pathToFileURL} from 'node:url';

async function refineJob(Align, align, job) {
  const groups = Array.isArray(job.groups) ? job.groups : [];
  if (!groups.length) return [];
  const audio = fs.openSync(job.audio, 'r');
  const duration = fs.fstatSync(audio).size / (16000 * 4);
  const results = new Array(groups.length);
  const maxWorkers = Math.max(1, Math.min(4, os.availableParallelism ? os.availableParallelism() : 4, groups.length));
  let cursor = 0;

  async function worker() {
    while (true) {
      const idx = cursor++;
      if (idx >= groups.length) return;
      const group = groups[idx];
      const words = group.words ?? [];
      if (!words.length || !Align.isSupported(group.language_code)) {
        results[idx] = {error: group.error || 'No acoustic word timing or unsupported language'};
        continue;
      }
      try {
        const start = Math.max(0, Math.floor((words[0].start - 1.5) * 16000));
        const end = Math.min(Math.floor(duration * 16000), Math.ceil((words.at(-1).end + 1.5) * 16000));
        if (end <= start) throw new Error('Invalid audio window');
        const bytes = Buffer.alloc((end - start) * 4);
        const count = fs.readSync(audio, bytes, 0, bytes.length, start * 4);
        if (count !== bytes.length) throw new Error('Incomplete audio window');
        let samples;
        if (bytes.byteOffset % 4 === 0) {
          samples = new Float32Array(bytes.buffer, bytes.byteOffset, end - start);
        } else {
          samples = new Float32Array(end - start);
          for (let i = 0; i < samples.length; i++) samples[i] = bytes.readFloatLE(i * 4);
        }
        const offset = start / 16000;
        const local = words.map(w => ({...w, start: w.start - offset, end: w.end - offset}));
        const refined = await align.refine(samples, 16000, local, {language: group.language_code});
        results[idx] = {words: refined.map(w => ({...w, start: w.start + offset, end: w.end + offset}))};
      } catch (error) {
        results[idx] = {error: String(error.message || error)};
      }
    }
  }

  try {
    await Promise.all(Array.from({length: maxWorkers}, () => worker()));
    return results;
  } finally {
    fs.closeSync(audio);
  }
}

if (process.argv[2] === '--serve') {
  const modulePath = process.argv[3];
  const cacheRoot = process.argv[4];
  const {Align} = await import(pathToFileURL(modulePath).href);
  const align = await Align.load({cacheRoot});
  process.stdout.write(JSON.stringify({ready: true}) + '\n');

  const rl = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  try {
    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const job = JSON.parse(trimmed);
        const results = await refineJob(Align, align, job);
        process.stdout.write(JSON.stringify({ok: true, results}) + '\n');
      } catch (error) {
        process.stdout.write(JSON.stringify({ok: false, error: String(error.message || error)}) + '\n');
      }
    }
  } finally {
    align.dispose();
  }
} else {
  const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const {Align} = await import(pathToFileURL(job.module).href);
  const align = await Align.load({cacheRoot: job.cache});
  try {
    const results = await refineJob(Align, align, job);
    fs.writeFileSync(job.output, JSON.stringify(results));
  } finally {
    align.dispose();
  }
}
