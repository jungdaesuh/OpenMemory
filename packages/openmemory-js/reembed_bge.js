// Re-embed the entire OpenMemory store from synthetic(1536) -> bge-m3(1024) via Ollama.
// Embeds ALL memories first; only then does a transactional schema swap (atomic — rolls back on error).
// HNSW index is rebuilt separately afterward. Requires: live server stopped, Ollama running with bge-m3.
const { Pool } = require("pg");
const http = require("http");

const OLLAMA = process.env.OLLAMA_URL || "http://localhost:11434";
const MODEL = process.env.OM_OLLAMA_MODEL || "bge-m3";
const DIM = +(process.env.OM_VEC_DIM || 1024);
const CONC = 8; // parallel Ollama embeds

const pg = new Pool({
  host: process.env.OM_PG_HOST || "localhost",
  port: +(process.env.OM_PG_PORT || 5432),
  database: process.env.OM_PG_DB || "openmemory",
  user: process.env.OM_PG_USER || process.env.USER,
  max: 6,
});

// new /api/embed endpoint: truncate:true (robust to over-length), returns embeddings[[...]]
const embed = (text) =>
  new Promise((res, rej) => {
    const body = JSON.stringify({ model: MODEL, input: text, truncate: true });
    const req = http.request(
      OLLAMA + "/api/embed",
      { method: "POST", headers: { "content-type": "application/json", "content-length": Buffer.byteLength(body) } },
      (r) => { let d = ""; r.on("data", (c) => (d += c)); r.on("end", () => {
        try { const j = JSON.parse(d); const e = (j.embeddings || [])[0]; e && e.length ? res(e) : rej(new Error("no embedding: " + d.slice(0, 120))); }
        catch (e) { rej(e); } }); },
    );
    req.on("error", rej); req.write(body); req.end();
  });

// text to embed: prefer content; fall back to tags + meta string-values; "" if truly empty
const textFor = (row) => {
  const c = (row.content || "").trim();
  if (c) return c;
  const parts = [];
  try { const t = JSON.parse(row.tags || "[]"); if (Array.isArray(t)) parts.push(...t.filter((x) => typeof x === "string")); } catch {}
  try { const m = JSON.parse(row.meta || "{}"); parts.push(...Object.values(m).filter((v) => typeof v === "string")); } catch {}
  return parts.join(", ").trim();
};

const vecToBuf = (v) => { const b = Buffer.allocUnsafe(v.length * 4); for (let i = 0; i < v.length; i++) b.writeFloatLE(v[i], i * 4); return b; };
const lit = (v) => "[" + v.join(",") + "]";

(async () => {
  const t0 = Date.now();
  // 1) capture (id, sector, user_id) + content for every existing vector row
  const rows = (await pg.query(
    "select v.id, v.sector, v.user_id, m.content, m.tags, m.meta from openmemory_vectors v join openmemory_memories m on m.id=v.id",
  )).rows;
  const byId = new Map();
  for (const r of rows) {
    if (!byId.has(r.id)) byId.set(r.id, { content: r.content, tags: r.tags, meta: r.meta, sectors: [] });
    byId.get(r.id).sectors.push({ sector: r.sector, user_id: r.user_id });
  }
  const ids = [...byId.keys()];
  console.log(`memories to re-embed: ${ids.length}  (vector rows: ${rows.length})`);

  // 2) embed ALL via bge-m3 first (no schema change yet); abort on any failure
  const vecById = new Map();
  let done = 0, fail = 0, skipped = 0;
  for (let i = 0; i < ids.length; i += CONC) {
    const batch = ids.slice(i, i + CONC);
    await Promise.all(batch.map(async (id) => {
      const text = textFor(byId.get(id));
      if (!text) { skipped++; return; } // truly empty (no content/tags/meta) -> leave without a vector
      try { const v = await embed(text); if (v.length !== DIM) throw new Error(`dim ${v.length}`); vecById.set(id, v); }
      catch (e) { fail++; console.error(`embed fail ${id}: ${e.message}`); }
    }));
    done += batch.length;
    if (done % 800 < CONC) console.log(`  embedded ${done}/${ids.length}  (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
  }
  if (fail > 0) throw new Error(`${fail} embeddings FAILED (network/dim) — aborting BEFORE any schema change (store untouched)`);
  console.log(`embedded ${vecById.size}, skipped ${skipped} truly-empty, in ${((Date.now() - t0) / 1000).toFixed(0)}s`);

  // 3) atomic transactional swap (PG DDL is transactional -> rolls back fully on error)
  const c = await pg.connect();
  let ins = 0;
  try {
    await c.query("SET synchronous_commit = off");
    await c.query("BEGIN");
    await c.query("DROP INDEX IF EXISTS public.openmemory_vectors_hnsw_idx");
    await c.query("TRUNCATE public.openmemory_vectors");
    await c.query(`ALTER TABLE public.openmemory_vectors ALTER COLUMN v TYPE vector(${DIM})`);
    for (const id of ids) {
      const v = vecById.get(id);
      if (!v) { // skipped (truly empty): clear stale 1536 mean_vec so nothing reads a wrong-dim vector
        await c.query("update public.openmemory_memories set mean_vec=NULL, mean_dim=NULL, compressed_vec=NULL where id=$1", [id]);
        continue;
      }
      const l = lit(v), buf = vecToBuf(v);
      for (const s of byId.get(id).sectors) {
        const r = await c.query(
          "insert into public.openmemory_vectors (id,sector,user_id,v,dim) values ($1,$2,$3,$4::vector,$5) on conflict (id,sector) do nothing",
          [id, s.sector, s.user_id, l, DIM]);
        ins += r.rowCount;
      }
      // keep memories.mean_vec consistent with the new model; null compressed_vec so decay regenerates it
      await c.query("update public.openmemory_memories set mean_vec=$2, mean_dim=$3, compressed_vec=NULL where id=$1", [id, buf, DIM]);
    }
    await c.query("COMMIT");
  } catch (e) { await c.query("ROLLBACK"); c.release(); throw new Error(`swap failed, rolled back (old vectors intact): ${e.message}`); }
  c.release();
  console.log(`inserted ${ins} vectors at ${DIM}-dim; updated ${ids.length} mean_vecs`);

  const chk = (await pg.query("select vector_dims(v) d, count(*) n from openmemory_vectors group by 1 order by 2 desc")).rows;
  console.log("vector dims now:", JSON.stringify(chk));
  await pg.end();
  console.log(`DONE in ${((Date.now() - t0) / 1000).toFixed(0)}s  (build HNSW next)`);
})().catch((e) => { console.error("REEMBED ERROR:", e); process.exit(1); });
