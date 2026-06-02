// Re-embed the 71 memories whose original 768-dim vectors were skipped during the
// SQLite->Postgres migration (the fixed-dim vector(1536) HNSW column can't hold 768-dim).
// Reuses OpenMemory's own synthetic embedder (gen_syn_emb) => 1536-dim, consistent with
// every other vector in the store. Preserves memory id/sector/timestamps; only adds vectors.
const path = require("path");
const sqlite3 = require("sqlite3");
const { Pool } = require("pg");
// Importing the built module runs db init() (idempotent: schema/index already exist).
const { gen_syn_emb } = require("./dist/memory/embed.js");

const SQLITE_PATH = path.resolve(__dirname, "data/openmemory.sqlite");
const VEC_DIM = 1536;

const sdb = new sqlite3.Database(SQLITE_PATH, sqlite3.OPEN_READONLY);
const sAll = (sql) =>
  new Promise((res, rej) => sdb.all(sql, (e, r) => (e ? rej(e) : res(r))));

const pg = new Pool({
  host: process.env.OM_PG_HOST || "localhost",
  port: +(process.env.OM_PG_PORT || 5432),
  database: process.env.OM_PG_DB || "openmemory",
  user: process.env.OM_PG_USER || process.env.USER,
});

(async () => {
  // the orphaned (id, sector) pairs + their content, straight from the SQLite source
  const rows = await sAll(
    "SELECT v.id, v.sector, v.user_id, m.content FROM vectors v JOIN memories m ON m.id=v.id WHERE v.dim=768",
  );
  console.log(`orphan 768-dim vectors to re-embed: ${rows.length}`);

  const c = await pg.connect();
  let ok = 0, bad = 0;
  try {
    for (const r of rows) {
      const vec = gen_syn_emb(r.content || "", r.sector); // hybrid-tier store path, 1536-dim
      if (vec.length !== VEC_DIM) { bad++; console.error(`dim ${vec.length} for ${r.id}/${r.sector}`); continue; }
      const res = await c.query(
        `insert into openmemory_vectors (id,sector,user_id,v,dim) values ($1,$2,$3,$4::vector,$5) on conflict (id,sector) do nothing`,
        [r.id, r.sector, r.user_id, "[" + vec.join(",") + "]", VEC_DIM],
      );
      ok += res.rowCount;
    }
  } finally {
    c.release();
  }
  console.log(`inserted=${ok} wrong_dim=${bad}`);

  const orphans = (await pg.query(
    "select count(*)::int n from openmemory_memories m where not exists (select 1 from openmemory_vectors v where v.id=m.id)",
  )).rows[0].n;
  const total = (await pg.query("select count(*)::int n from openmemory_vectors")).rows[0].n;
  console.log(`remaining orphan memories: ${orphans}  |  total vectors: ${total}`);

  sdb.close();
  await pg.end();
  console.log("DONE");
  process.exit(0);
})().catch((e) => { console.error("REEMBED ERROR:", e); process.exit(1); });
