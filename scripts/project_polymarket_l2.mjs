// Project a verified historical Parquet file into the replay's offline JSONL input.
import { createHash } from "node:crypto";
import { open, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { zstdDecompressSync } from "node:zlib";

const MAX_INPUT_BYTES = 32 * 1024 * 1024;

async function readVerified(input, expectedSha256) {
    const handle = await open(input, "r");
    try {
        const info = await handle.stat();
        if (!info.isFile() || info.size > MAX_INPUT_BYTES) {
            throw new Error("Expected a regular Parquet file of at most 32 MiB");
        }
        // The bounded stream also detects growth after stat.
        const chunks = [];
        for await (const chunk of handle.createReadStream({ end: MAX_INPUT_BYTES, autoClose: false })) {
            chunks.push(chunk);
        }
        const bytes = Buffer.concat(chunks);
        if (bytes.length > MAX_INPUT_BYTES) {
            throw new Error("Parquet input exceeded 32 MiB");
        }
        const digest = createHash("sha256").update(bytes).digest("hex");
        if (digest !== expectedSha256.toLowerCase()) {
            throw new Error(`Parquet SHA-256 mismatch: expected ${expectedSha256}, got ${digest}`);
        }
        return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    } finally {
        await handle.close();
    }
}

function project(row, index) {
    const {
        market_slug, token_id, outcome, market_end_at, captured_at,
        bid_prices, bid_sizes, ask_prices, ask_sizes, crossed, is_winning_outcome,
    } = row;
    const validNumbers = (values) => Array.isArray(values) && values.every(Number.isFinite);
    if (typeof market_slug !== "string" || !market_slug
            || typeof token_id !== "string" || !token_id
            || !["Up", "Down"].includes(outcome)
            || ![market_end_at, captured_at].every((time) =>
                time instanceof Date && Number.isFinite(time.getTime()))
            || ![bid_prices, bid_sizes, ask_prices, ask_sizes].every(validNumbers)
            || typeof crossed !== "boolean" || typeof is_winning_outcome !== "boolean") {
        throw new Error(`Invalid historical input schema at row ${index + 1}`);
    }
    return {
        market_slug, token_id, outcome,
        market_end_at: market_end_at.toISOString(),
        captured_at: captured_at.toISOString(),
        bid_prices, bid_sizes, ask_prices, ask_sizes, crossed, is_winning_outcome,
    };
}

async function main(args) {
    const [input, output, readerPath, digest] = args;
    if (args.length !== 4 || !/^[a-f\d]{64}$/i.test(digest)) {
        throw new Error("Usage: node scripts/project_polymarket_l2.mjs <parquet> <out.jsonl> <hyparquet-module-file> <expected-sha256>");
    }
    const verified = await readVerified(input, digest);
    const { parquetReadObjects } = await import(pathToFileURL(resolve(readerPath)).href);
    const rows = await parquetReadObjects({ file: verified, compressors: { ZSTD: zstdDecompressSync } });
    const projected = rows.map(project);
    await writeFile(output, (function* () {
        for (const row of projected) yield JSON.stringify(row) + "\n";
    })(), { flag: "wx" });
    console.log(`Projected ${projected.length} rows to ${output}`);
}

try {
    await main(process.argv.slice(2));
} catch (error) {
    console.error(error.message);
    process.exitCode = 1;
}
