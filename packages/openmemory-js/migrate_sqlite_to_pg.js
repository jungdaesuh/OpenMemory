// One-time data migration: SQLite (sqlite-compat brute-force store) -> Postgres + pgvector.
// Batched multi-row inserts. Idempotent (ON CONFLICT DO NOTHING) -> safe to re-run.
const path = require("path");
const sqlite3 = require("sqlite3");
const { Pool } = require("pg");

const SQLITE_PATH = path.resolve(__dirname, "data/openmemory.sqlite");
const VEC_DIM = 1536;
const BATCH = 400;

const sdb = new sqlite3.Database(SQLITE_PATH, sqlite3.OPEN_READONLY);
const sAll = (sql) =>
  new Promise((res, rej) => sdb.all(sql, (e, rows) => (e ? rej(e) : res(rows))));

const pg = new Pool({
  host: process.env.OM_PG_HOST || "localhost",
  port: +(process.env.OM_PG_PORT || 5432),
  database: process.env.OM_PG_DB || "openmemory",
  user: process.env.OM_PG_USER || process.env.USER,
  max: 4,
});

const bufToVecLiteral = (b) => {
  const out = new Array(b.length / 4);
  for (let i = 0, j = 0; i < b.length; i += 4, j++) out[j] = b.readFloatLE(i);
  return "[" + out.join(",") + "]";
};

// rows: sqlite rows; table; cols: pg column names; mapRow -> param array or null (skip);
// casts: { colIndex: "::vector" } for typed placeholders.
async function copyBatch(name, rows, table, cols, mapRow, casts = {}) {
  const mapped = [];
  let skipped = 0;
  for (const r of rows) {
    const p = mapRow(r);
    if (p === null) skipped++;
    else mapped.push(p);
  }
  const c = await pg.connect();
  let ok = 0;
  try {
    await c.query("SET synchronous_commit = off");
    const n = cols.length;
    for (let i = 0; i < mapped.length; i += BATCH) {
      const chunk = mapped.slice(i, i + BATCH);
      const params = [];
      const tuples = chunk.map((row) => {
        const ph = row.map((v, ci) => {
          params.push(v);
          return "$" + params.length + (casts[ci] || "");
        });
        return "(" + ph.join(",") + ")";
      });
      const sql = `insert into ${table} (${cols.join(",")}) values ${tuples.join(",")} on conflict do nothing`;
      const res = await c.query(sql, params);
      ok += res.rowCount;
    }
  } finally {
    c.release();
  }
  console.log(`[${name}] source=${rows.length} inserted=${ok} skipped=${skipped} (conflict/no-op=${rows.length - ok - skipped})`);
  return ok;
}

(async () => {
  const t0 = Date.now();

  // 1) memories
  {
    const rows = await sAll("SELECT * FROM memories");
    await copyBatch("memories", rows, "openmemory_memories",
      ["id","user_id","segment","content","simhash","primary_sector","tags","meta","created_at","updated_at","last_seen_at","salience","decay_lambda","version","mean_dim","mean_vec","compressed_vec","feedback_score"],
      (r) => [r.id,r.user_id,r.segment,r.content,r.simhash,r.primary_sector,r.tags,r.meta,r.created_at,r.updated_at,r.last_seen_at,r.salience,r.decay_lambda,r.version,r.mean_dim,r.mean_vec,r.compressed_vec,r.feedback_score]);
  }

  // 2) vectors (only VEC_DIM-dim rows)
  {
    const rows = await sAll("SELECT id,sector,user_id,v,dim FROM vectors");
    await copyBatch("vectors", rows, "openmemory_vectors",
      ["id","sector","user_id","v","dim"],
      (r) => (r.dim !== VEC_DIM || !r.v || r.v.length !== VEC_DIM * 4) ? null
        : [r.id, r.sector, r.user_id, bufToVecLiteral(r.v), r.dim],
      { 3: "::vector" });
  }

  // 3) waypoints
  {
    const rows = await sAll("SELECT * FROM waypoints");
    await copyBatch("waypoints", rows, "openmemory_waypoints",
      ["src_id","dst_id","user_id","weight","created_at","updated_at"],
      (r) => [r.src_id,r.dst_id,r.user_id,r.weight,r.created_at,r.updated_at]);
  }

  // 4) temporal_facts
  const rowsF = await sAll("SELECT * FROM temporal_facts");
  const factIds = new Set(rowsF.map((r) => r.id));
  await copyBatch("temporal_facts", rowsF, "temporal_facts",
    ["id","user_id","subject","predicate","object","valid_from","valid_to","confidence","last_updated","metadata"],
    (r) => [r.id,r.user_id,r.subject,r.predicate,r.object,r.valid_from,r.valid_to,r.confidence,r.last_updated,r.metadata]);

  // 5) temporal_edges (FK -> temporal_facts: drop orphans)
  {
    const rows = await sAll("SELECT * FROM temporal_edges");
    await copyBatch("temporal_edges", rows, "temporal_edges",
      ["id","source_id","target_id","relation_type","valid_from","valid_to","weight","metadata"],
      (r) => (factIds.has(r.source_id) && factIds.has(r.target_id))
        ? [r.id,r.source_id,r.target_id,r.relation_type,r.valid_from,r.valid_to,r.weight,r.metadata] : null);
  }

  // 6) users
  {
    const rows = await sAll("SELECT * FROM users");
    await copyBatch("users", rows, "openmemory_users",
      ["user_id","summary","reflection_count","created_at","updated_at"],
      (r) => [r.user_id,r.summary,r.reflection_count,r.created_at,r.updated_at]);
  }

  console.log("\n=== Postgres row counts ===");
  for (const t of ["openmemory_memories","openmemory_vectors","openmemory_waypoints","temporal_facts","temporal_edges","openmemory_users"]) {
    const { rows } = await pg.query(`select count(*)::int n from ${t}`);
    console.log(`${t}: ${rows[0].n}`);
  }
  console.log(`\nDONE in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  sdb.close();
  await pg.end();
})().catch((e) => { console.error("MIGRATION ERROR:", e); process.exit(1); });
