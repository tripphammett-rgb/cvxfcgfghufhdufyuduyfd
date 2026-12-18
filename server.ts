import 'dotenv/config';
import dns from 'node:dns/promises';
import fs from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import express, { type Request, type Response } from 'express';
import { GoogleGenAI } from '@google/genai';
import {
  isDisallowedIpAddress,
  rewriteCssUrls,
  rewriteHtmlForProxy,
  validateProxyTargetUrl,
} from './src/proxy/proxySafety.ts';
import { type AnimeFeedPayload, type AnimeMediaItem, stripHtmlTags } from './src/anime/animeTypes.ts';
import { type MusicFeedPayload, type MusicTrack, upgradeArtworkUrl } from './src/music/musicTypes.ts';
import { AI_PERSONAS } from './src/ai/aiHelpers.ts';
import {
  CONSOLE_LABELS,
  deriveTitleFromRomFileName,
  inferConsoleFromExtension,
  isAllowedRomFileName,
  MAX_SHARED_ROM_BYTES,
  sanitizeRomFileName,
  sanitizeSharedGamePort,
  SHARED_CONSOLE_IDS,
  type SharedConsoleId,
  type SharedGamePort,
  type SharedRomMeta,
} from './src/shared/sharedTypes.ts';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

const PORT = Number(process.env.PORT) || 3000;
const ANILIST_ENDPOINT = 'https://graphql.anilist.co';
const ITUNES_ENDPOINT = 'https://itunes.apple.com/search';
const MAX_PROXY_BYTES = 6 * 1024 * 1024;
const MAX_REDIRECTS = 4;
const CACHE_TTL_MS = 5 * 60 * 1000;

interface CachedEntry<T> {
  expiresAt: number;
  data: T;
}

let cachedFeed: CachedEntry<AnimeFeedPayload> | null = null;
const cachedSearch = new Map<string, CachedEntry<AnimeMediaItem[]>>();
let cachedMusicFeed: CachedEntry<MusicFeedPayload> | null = null;
const cachedMusicSearch = new Map<string, CachedEntry<MusicTrack[]>>();

interface AniListRawMedia {
  id: number;
  title?: { english?: string | null; romaji?: string | null };
  description?: string | null;
  coverImage?: { extraLarge?: string | null; large?: string | null };
  bannerImage?: string | null;
  averageScore?: number | null;
  seasonYear?: number | null;
  format?: string | null;
  episodes?: number | null;
  status?: string | null;
  genres?: string[] | null;
  trailer?: { id?: string | null; site?: string | null } | null;
  nextAiringEpisode?: { episode: number; timeUntilAiring: number } | null;
  siteUrl?: string | null;
}

function mapAniListMedia(m: AniListRawMedia): AnimeMediaItem {
  const title = m.title?.english?.trim() || m.title?.romaji?.trim() || `Series #${m.id}`;
  return {
    id: m.id,
    title,
    romajiTitle: m.title?.romaji?.trim() || title,
    description: stripHtmlTags(m.description),
    coverImage: m.coverImage?.extraLarge || m.coverImage?.large || '',
    bannerImage: m.bannerImage || m.coverImage?.extraLarge || m.coverImage?.large || '',
    score: typeof m.averageScore === 'number' ? Number((m.averageScore / 10).toFixed(1)) : null,
    year: m.seasonYear ?? null,
    format: m.format || 'TV',
    episodes: m.episodes ?? null,
    status: m.status || 'RELEASING',
    genres: Array.isArray(m.genres) ? m.genres.slice(0, 4) : [],
    trailerId: m.trailer?.id || null,
    trailerSite: m.trailer?.site || null,
    nextAiringEpisode: m.nextAiringEpisode ?? null,
    siteUrl: m.siteUrl || `https://anilist.co/anime/${m.id}`,
  };
}

const FALLBACK_ANIME: AnimeMediaItem[] = [
  {
    id: 154587,
    title: 'Frieren: Beyond Journey’s End',
    romajiTitle: 'Sousou no Frieren',
    description:
      'After a ten-year quest to defeat the Demon King, elven mage Frieren begins a quiet new journey across the continent to understand humanity and memory.',
    coverImage: '',
    bannerImage: '',
    score: 9.1,
    year: 2023,
    format: 'TV',
    episodes: 28,
    status: 'FINISHED',
    genres: ['Adventure', 'Drama', 'Fantasy'],
    trailerId: 'ZEkwCGJ3o7M',
    trailerSite: 'youtube',
    nextAiringEpisode: null,
    siteUrl: 'https://anilist.co/anime/154587',
  },
  {
    id: 166240,
    title: 'Solo Leveling',
    romajiTitle: 'Ore dake Level Up na Ken',
    description:
      'In a world of dimensional gates and hunters, the weakest E-rank hunter gains a mysterious leveling system after surviving a hidden double dungeon.',
    coverImage: '',
    bannerImage: '',
    score: 8.3,
    year: 2024,
    format: 'TV',
    episodes: 12,
    status: 'FINISHED',
    genres: ['Action', 'Adventure', 'Fantasy'],
    trailerId: '1kQwJ9m_Z3A',
    trailerSite: 'youtube',
    nextAiringEpisode: null,
    siteUrl: 'https://anilist.co/anime/151807',
  },
  {
    id: 163134,
    title: 'Dandadan',
    romajiTitle: 'Dandadan',
    description:
      'Two high schoolers—one obsessed with ghosts, the other with UFOs—collide in a chaotic supernatural dash across urban legends.',
    coverImage: '',
    bannerImage: '',
    score: 8.5,
    year: 2024,
    format: 'TV',
    episodes: 12,
    status: 'FINISHED',
    genres: ['Action', 'Comedy', 'Sci-Fi'],
    trailerId: '0XJxfbN36Uw',
    trailerSite: 'youtube',
    nextAiringEpisode: null,
    siteUrl: 'https://anilist.co/anime/171018',
  },
];

async function queryAniList(query: string, variables: Record<string, unknown> = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const res = await fetch(ANILIST_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ query, variables }),
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`AniList HTTP ${res.status}`);
    }
    const json = (await res.json()) as { data?: Record<string, unknown> };
    return json.data ?? {};
  } finally {
    clearTimeout(timeout);
  }
}

const FEED_QUERY = `
query {
  trending: Page(page: 1, perPage: 14) {
    media(type: ANIME, sort: TRENDING_DESC, isAdult: false) {
      id title { english romaji } description(asHtml: false)
      coverImage { extraLarge large } bannerImage
      averageScore seasonYear format episodes status genres
      trailer { id site }
      nextAiringEpisode { episode timeUntilAiring }
      siteUrl
    }
  }
  popular: Page(page: 1, perPage: 12) {
    media(type: ANIME, sort: POPULARITY_DESC, isAdult: false) {
      id title { english romaji } description(asHtml: false)
      coverImage { extraLarge large } bannerImage
      averageScore seasonYear format episodes status genres
      trailer { id site }
      siteUrl
    }
  }
  topRated: Page(page: 1, perPage: 12) {
    media(type: ANIME, sort: SCORE_DESC, isAdult: false) {
      id title { english romaji } description(asHtml: false)
      coverImage { extraLarge large } bannerImage
      averageScore seasonYear format episodes status genres
      trailer { id site }
      siteUrl
    }
  }
  upcoming: Page(page: 1, perPage: 10) {
    media(type: ANIME, status: NOT_YET_RELEASED, sort: POPULARITY_DESC, isAdult: false) {
      id title { english romaji } description(asHtml: false)
      coverImage { extraLarge large } bannerImage
      averageScore seasonYear format episodes status genres
      trailer { id site }
      siteUrl
    }
  }
}
`;

const SEARCH_QUERY = `
query ($search: String, $genre: String) {
  Page(page: 1, perPage: 24) {
    media(type: ANIME, search: $search, genre: $genre, sort: POPULARITY_DESC, isAdult: false) {
      id title { english romaji } description(asHtml: false)
      coverImage { extraLarge large } bannerImage
      averageScore seasonYear format episodes status genres
      trailer { id site }
      nextAiringEpisode { episode timeUntilAiring }
      siteUrl
    }
  }
}
`;

async function assertPublicDnsHost(url: URL): Promise<void> {
  const host = url.hostname.replace(/^\[|\]$/g, '');
  if (net.isIP(host) !== 0) {
    if (isDisallowedIpAddress(host)) {
      throw new Error('Private or loopback IP address blocked.');
    }
    return;
  }
  const records = await dns.lookup(host, { all: true });
  if (!records.length) {
    throw new Error('Could not resolve host address.');
  }
  for (const rec of records) {
    if (isDisallowedIpAddress(rec.address)) {
      throw new Error('Target resolved to a private or internal network address.');
    }
  }
}

async function fetchSafeWithRedirects(startUrl: URL): Promise<{
  finalUrl: string;
  upstreamRes: globalThis.Response;
}> {
  let current = startUrl;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    await assertPublicDnsHost(current);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);
    let upstreamRes: globalThis.Response;
    try {
      upstreamRes = await fetch(current.toString(), {
        method: 'GET',
        redirect: 'manual',
        headers: {
          'User-Agent':
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
          Accept:
            'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
          'Accept-Language': 'en-US,en;q=0.9',
        },
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }

    if (upstreamRes.status >= 300 && upstreamRes.status < 400) {
      const loc = upstreamRes.headers.get('location');
      if (!loc) {
        return { finalUrl: current.toString(), upstreamRes };
      }
      const nextRaw = new URL(loc, current).toString();
      const validated = validateProxyTargetUrl(nextRaw);
      if (!validated.ok) {
        throw new Error(validated.reason);
      }
      current = validated.url;
      continue;
    }

    return { finalUrl: current.toString(), upstreamRes };
  }
  throw new Error('Too many redirects from target URL.');
}

function renderProxyErrorPage(message: string, targetUrl: string): string {
  const safeMsg = message
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const safeUrl = targetUrl
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  return `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Proxy Notice</title>
<style>
  body { margin:0; background:#0B0B10; color:#F4F4F8; font-family:system-ui,-apple-system,sans-serif; display:grid; place-items:center; min-height:100vh; padding:24px; }
  .box { max-width:520px; background:#14141D; border:1px solid rgba(255,255,255,0.1); border-radius:16px; padding:24px; }
  h1 { margin:0 0 8px; font-size:18px; color:#F87171; }
  p { margin:0 0 10px; font-size:14px; line-height:1.5; color:#B4B4C2; }
  code { display:block; background:#09090D; padding:10px 12px; border-radius:8px; font-size:12px; color:#E4E4EE; word-break:break-all; }
</style></head>
<body>
  <div class="box">
    <h1>Unable to load page through proxy</h1>
    <p>${safeMsg}</p>
    ${safeUrl ? `<code>${safeUrl}</code>` : ''}
  </div>
</body></html>`;
}

const SHARED_DATA_DIR = path.resolve('data');
const SHARED_ROMS_DIR = path.join(SHARED_DATA_DIR, 'roms');
const SHARED_PORTS_FILE = path.join(SHARED_DATA_DIR, 'shared-ports.json');
const SHARED_ROMS_FILE = path.join(SHARED_DATA_DIR, 'shared-roms.json');

let storeQueue: Promise<unknown> = Promise.resolve();
function runStoreOp<T>(fn: () => Promise<T>): Promise<T> {
  const next = storeQueue.then(fn, fn);
  storeQueue = next.catch(() => {});
  return next;
}

async function ensureSharedDirs(): Promise<void> {
  await fs.mkdir(SHARED_ROMS_DIR, { recursive: true });
}

async function readJsonArray<T>(filePath: string): Promise<T[]> {
  try {
    const raw = await fs.readFile(filePath, 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

async function writeJsonAtomic(filePath: string, data: unknown): Promise<void> {
  await ensureSharedDirs();
  const tmpPath = `${filePath}.${Date.now()}-${Math.random().toString(36).slice(2, 6)}.tmp`;
  await fs.writeFile(tmpPath, JSON.stringify(data, null, 2), 'utf8');
  await fs.rename(tmpPath, filePath);
}

function decodeHeaderSafe(val: string | string[] | undefined): string {
  const first = Array.isArray(val) ? val[0] : val;
  if (!first) return '';
  try {
    return decodeURIComponent(first);
  } catch {
    return first;
  }
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '5mb' }));

  // Global Shared Game Ports (visible to every user on the site)
  app.get('/api/shared-ports', async (_req: Request, res: Response) => {
    try {
      const ports = await readJsonArray<SharedGamePort>(SHARED_PORTS_FILE);
      res.setHeader('Cache-Control', 'no-store');
      res.json({ ports });
    } catch {
      res.json({ ports: [] });
    }
  });

  app.post('/api/shared-ports', async (req: Request, res: Response) => {
    const rawBody = req.body as { entry?: unknown; entries?: unknown[] } | null;
    const rawList = Array.isArray(rawBody?.entries)
      ? rawBody.entries
      : rawBody?.entry
      ? [rawBody.entry]
      : [];

    const validEntries = rawList
      .map((item) => sanitizeSharedGamePort(item))
      .filter((item): item is SharedGamePort => item !== null);

    if (validEntries.length === 0) {
      res.status(400).json({
        error: 'Provide a valid game port with a title and safe URL or HTML5 code.',
      });
      return;
    }

    try {
      const result = await runStoreOp(async () => {
        const current = await readJsonArray<SharedGamePort>(SHARED_PORTS_FILE);
        const byId = new Map<string, SharedGamePort>(current.map((p) => [p.id, p]));
        for (const entry of validEntries) {
          byId.set(entry.id, entry);
        }
        const merged = Array.from(byId.values()).sort(
          (a, b) => (b.sharedAt ?? 0) - (a.sharedAt ?? 0)
        );
        await writeJsonAtomic(SHARED_PORTS_FILE, merged);
        return merged;
      });
      res.status(201).json({ ports: result, added: validEntries });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Could not save shared game port.';
      res.status(500).json({ error: msg });
    }
  });

  app.delete('/api/shared-ports/:id', async (req: Request, res: Response) => {
    const targetId = String(req.params.id || '').trim();
    if (!targetId) {
      res.status(400).json({ error: 'Missing port ID.' });
      return;
    }
    try {
      const ports = await runStoreOp(async () => {
        const current = await readJsonArray<SharedGamePort>(SHARED_PORTS_FILE);
        const filtered = current.filter((p) => p.id !== targetId);
        await writeJsonAtomic(SHARED_PORTS_FILE, filtered);
        return filtered;
      });
      res.json({ ports });
    } catch {
      res.status(500).json({ error: 'Could not remove shared game port.' });
    }
  });

  // Global Shared ROM Cartridges (N64 / SNES / NES / GB / GBC / GBA)
  app.get('/api/shared-roms', async (_req: Request, res: Response) => {
    try {
      const roms = await readJsonArray<SharedRomMeta>(SHARED_ROMS_FILE);
      res.setHeader('Cache-Control', 'no-store');
      res.json({ roms });
    } catch {
      res.json({ roms: [] });
    }
  });

  app.post(
    '/api/shared-roms',
    express.raw({ type: '*/*', limit: MAX_SHARED_ROM_BYTES }),
    async (req: Request, res: Response) => {
      const rawBuf = Buffer.isBuffer(req.body) ? req.body : Buffer.alloc(0);
      if (rawBuf.byteLength === 0) {
        res.status(400).json({ error: 'ROM binary file payload is empty.' });
        return;
      }
      if (rawBuf.byteLength > MAX_SHARED_ROM_BYTES) {
        res.status(413).json({ error: 'ROM file exceeds 64 MB shared upload limit.' });
        return;
      }

      const rawFileName = decodeHeaderSafe(req.headers['x-rom-filename']) || 'cartridge.nes';
      const fileName = sanitizeRomFileName(rawFileName);
      if (!isAllowedRomFileName(fileName)) {
        res.status(400).json({
          error:
            'Unsupported ROM format. Supported: .n64, .z64, .v64, .sfc, .smc, .nes, .gb, .gbc, .gba',
        });
        return;
      }

      const headerConsole = decodeHeaderSafe(req.headers['x-rom-console']).toLowerCase();
      const inferredConsole = inferConsoleFromExtension(fileName);
      const consoleId: SharedConsoleId = SHARED_CONSOLE_IDS.includes(
        headerConsole as SharedConsoleId
      )
        ? (headerConsole as SharedConsoleId)
        : inferredConsole ?? 'nes';

      const rawTitle = decodeHeaderSafe(req.headers['x-rom-title']).trim();
      const title = (rawTitle || deriveTitleFromRomFileName(fileName)).slice(0, 60);
      const formatNote =
        decodeHeaderSafe(req.headers['x-rom-format-note']).trim().slice(0, 120) ||
        `${CONSOLE_LABELS[consoleId].shortName} Cartridge ROM`;
      const rawAccent = decodeHeaderSafe(req.headers['x-rom-accent']).trim();
      const accentColor = /^#[0-9a-fA-F]{3,8}$/.test(rawAccent)
        ? rawAccent
        : CONSOLE_LABELS[consoleId].accentColor;

      const id = `rom-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const meta: SharedRomMeta = {
        id,
        title,
        fileName,
        consoleId,
        size: rawBuf.byteLength,
        formatNote,
        addedAt: Date.now(),
        accentColor,
      };

      try {
        const roms = await runStoreOp(async () => {
          await ensureSharedDirs();
          const romFilePath = path.join(SHARED_ROMS_DIR, `${id}.bin`);
          await fs.writeFile(romFilePath, rawBuf);
          const current = await readJsonArray<SharedRomMeta>(SHARED_ROMS_FILE);
          const next = [meta, ...current];
          await writeJsonAtomic(SHARED_ROMS_FILE, next);
          return next;
        });
        res.status(201).json({ rom: meta, roms });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to store shared ROM.';
        res.status(500).json({ error: msg });
      }
    }
  );

  app.get('/api/shared-roms/:id/file', async (req: Request, res: Response) => {
    const id = String(req.params.id || '').trim();
    const roms = await readJsonArray<SharedRomMeta>(SHARED_ROMS_FILE);
    const meta = roms.find((r) => r.id === id);
    if (!meta) {
      res.status(404).json({ error: 'Shared ROM not found.' });
      return;
    }

    const romPath = path.join(SHARED_ROMS_DIR, `${meta.id}.bin`);
    try {
      const data = await fs.readFile(romPath);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.setHeader(
        'Content-Disposition',
        `inline; filename="${sanitizeRomFileName(meta.fileName).replace(/"/g, '')}"`
      );
      res.send(data);
    } catch {
      res.status(404).json({ error: 'Shared ROM file missing on server.' });
    }
  });

  app.delete('/api/shared-roms/:id', async (req: Request, res: Response) => {
    const id = String(req.params.id || '').trim();
    if (!id) {
      res.status(400).json({ error: 'Missing ROM ID.' });
      return;
    }
    try {
      const roms = await runStoreOp(async () => {
        const current = await readJsonArray<SharedRomMeta>(SHARED_ROMS_FILE);
        const target = current.find((r) => r.id === id);
        const next = current.filter((r) => r.id !== id);
        await writeJsonAtomic(SHARED_ROMS_FILE, next);
        if (target) {
          await fs.unlink(path.join(SHARED_ROMS_DIR, `${target.id}.bin`)).catch(() => {});
        }
        return next;
      });
      res.json({ roms });
    } catch {
      res.status(500).json({ error: 'Could not delete shared ROM.' });
    }
  });

  app.get('/api/anime', async (_req: Request, res: Response) => {
    const now = Date.now();
    if (cachedFeed && cachedFeed.expiresAt > now) {
      res.json(cachedFeed.data);
      return;
    }

    try {
      const data = await queryAniList(FEED_QUERY);
      const trendingList = ((data.trending as { media?: AniListRawMedia[] })?.media ?? []).map(
        mapAniListMedia
      );
      const popularList = ((data.popular as { media?: AniListRawMedia[] })?.media ?? []).map(
        mapAniListMedia
      );
      const topList = ((data.topRated as { media?: AniListRawMedia[] })?.media ?? []).map(
        mapAniListMedia
      );
      const upcomingList = ((data.upcoming as { media?: AniListRawMedia[] })?.media ?? []).map(
        mapAniListMedia
      );

      const payload: AnimeFeedPayload = {
        spotlight: trendingList.slice(0, 6),
        trending: trendingList,
        popular: popularList,
        topRated: topList,
        upcoming: upcomingList,
        source: 'anilist',
      };
      cachedFeed = { expiresAt: now + CACHE_TTL_MS, data: payload };
      res.json(payload);
    } catch {
      res.json({
        spotlight: FALLBACK_ANIME,
        trending: FALLBACK_ANIME,
        popular: FALLBACK_ANIME,
        topRated: FALLBACK_ANIME,
        upcoming: FALLBACK_ANIME,
        source: 'fallback',
      } satisfies AnimeFeedPayload);
    }
  });

  app.get('/api/anime/search', async (req: Request, res: Response) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim() : '';
    const genre = typeof req.query.genre === 'string' ? req.query.genre.trim() : '';
    const cacheKey = `${q.toLowerCase()}::${genre.toLowerCase()}`;
    const now = Date.now();

    const hit = cachedSearch.get(cacheKey);
    if (hit && hit.expiresAt > now) {
      res.json({ items: hit.data });
      return;
    }

    try {
      const variables: Record<string, unknown> = {};
      if (q) variables.search = q;
      if (genre && genre !== 'All') variables.genre = genre;
      const data = await queryAniList(SEARCH_QUERY, variables);
      const items = ((data.Page as { media?: AniListRawMedia[] })?.media ?? []).map(
        mapAniListMedia
      );
      cachedSearch.set(cacheKey, { expiresAt: now + CACHE_TTL_MS, data: items });
      res.json({ items });
    } catch {
      const filtered = FALLBACK_ANIME.filter((item) => {
        const matchQ = !q || item.title.toLowerCase().includes(q.toLowerCase());
        const matchG = !genre || genre === 'All' || item.genres.includes(genre);
        return matchQ && matchG;
      });
      res.json({ items: filtered });
    }
  });

  async function fetchItunesTracks(term: string, limit = 16): Promise<MusicTrack[]> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 7000);
    try {
      const url = `${ITUNES_ENDPOINT}?term=${encodeURIComponent(term)}&media=music&entity=song&limit=${limit}`;
      const res = await fetch(url, { signal: controller.signal });
      if (!res.ok) throw new Error(`iTunes HTTP ${res.status}`);
      const json = (await res.json()) as {
        results?: Array<{
          trackId?: number;
          trackName?: string;
          artistName?: string;
          collectionName?: string;
          primaryGenreName?: string;
          artworkUrl100?: string;
          previewUrl?: string;
          trackTimeMillis?: number;
          trackViewUrl?: string;
        }>;
      };
      const items = json.results ?? [];
      return items
        .filter((r) => Boolean(r.trackId && r.trackName && r.previewUrl))
        .map((r) => ({
          id: `itunes-${r.trackId}`,
          title: r.trackName || 'Untitled Track',
          artist: r.artistName || 'Unknown Artist',
          album: r.collectionName || 'Single',
          genre: r.primaryGenreName || 'Music',
          artworkUrl: upgradeArtworkUrl(r.artworkUrl100),
          previewUrl: r.previewUrl || '',
          durationSec: r.trackTimeMillis ? Math.round(r.trackTimeMillis / 1000) : 30,
          externalUrl: r.trackViewUrl,
        }));
    } finally {
      clearTimeout(timeout);
    }
  }

  app.get('/api/music', async (_req: Request, res: Response) => {
    const now = Date.now();
    if (cachedMusicFeed && cachedMusicFeed.expiresAt > now) {
      res.json(cachedMusicFeed.data);
      return;
    }

    const queries = [
      { key: 'quickPicks', term: 'billboard hot 100 pop' },
      { key: 'lofi', term: 'lofi chill beats study' },
      { key: 'animeOst', term: 'yoasobi lisa anime' },
      { key: 'hipHop', term: 'kendrick drake travis scott' },
      { key: 'synthwave', term: 'synthwave retrowave midnight' },
    ] as const;

    const settled = await Promise.allSettled(
      queries.map((q) => fetchItunesTracks(q.term, 14))
    );

    const bucket = (idx: number): MusicTrack[] =>
      settled[idx]?.status === 'fulfilled' ? settled[idx].value : [];

    const payload: MusicFeedPayload = {
      quickPicks: bucket(0),
      lofi: bucket(1),
      animeOst: bucket(2),
      hipHop: bucket(3),
      synthwave: bucket(4),
      source: settled.some((s) => s.status === 'fulfilled' && s.value.length > 0)
        ? 'itunes'
        : 'fallback',
    };

    if (payload.source === 'itunes') {
      cachedMusicFeed = { expiresAt: now + CACHE_TTL_MS, data: payload };
    }
    res.json(payload);
  });

  app.get('/api/music/search', async (req: Request, res: Response) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim() : '';
    if (!q) {
      res.json({ items: [] });
      return;
    }
    const cacheKey = q.toLowerCase();
    const now = Date.now();
    const hit = cachedMusicSearch.get(cacheKey);
    if (hit && hit.expiresAt > now) {
      res.json({ items: hit.data });
      return;
    }
    try {
      const items = await fetchItunesTracks(q, 24);
      cachedMusicSearch.set(cacheKey, { expiresAt: now + CACHE_TTL_MS, data: items });
      res.json({ items });
    } catch {
      res.json({ items: [] });
    }
  });

  app.post('/api/ai/chat', async (req: Request, res: Response) => {
    const prompt = typeof req.body?.prompt === 'string' ? req.body.prompt.trim() : '';
    const personaId = typeof req.body?.persona === 'string' ? req.body.persona : 'assistant';
    const previousInteractionId =
      typeof req.body?.previousInteractionId === 'string' && req.body.previousInteractionId.trim()
        ? req.body.previousInteractionId.trim()
        : undefined;
    const history = Array.isArray(req.body?.history)
      ? (req.body.history as Array<{ role?: string; text?: string }>)
          .filter((h) => h && typeof h.text === 'string' && h.text.trim())
          .slice(-8)
      : [];

    if (!prompt) {
      res.status(400).json({ error: 'Enter a message for Launchpad AI.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Gemini API key is not configured. Please check Settings > Secrets in AI Studio.',
      });
      return;
    }

    const personaCfg = AI_PERSONAS.find((p) => p.id === personaId) ?? AI_PERSONAS[0];

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    const streamTurn = async (usePreviousId: boolean) => {
      const contextInput =
        !usePreviousId && history.length > 0
          ? `${history
              .map((h) => `${h.role === 'user' ? 'User' : 'Assistant'}: ${h.text}`)
              .join('\n\n')}\n\nUser: ${prompt}`
          : prompt;

      const stream = await ai.interactions.create({
        model: 'gemini-4-hydrogen',
        input: contextInput,
        ...(usePreviousId && previousInteractionId
          ? { previous_interaction_id: previousInteractionId }
          : {}),
        system_instruction: personaCfg.systemInstruction,
        generation_config: {
          thinking_level: personaId === 'coder' || personaId === 'tutor' ? 'medium' : 'low',
        },
        stream: true,
      });

      for await (const event of stream) {
        if (
          (event.event_type === 'interaction.created' ||
            event.event_type === 'interaction.completed') &&
          event.interaction?.id
        ) {
          res.write(`data: ${JSON.stringify({ type: 'meta', interactionId: event.interaction.id })}\n\n`);
        } else if (
          event.event_type === 'step.delta' &&
          event.delta?.type === 'text' &&
          event.delta.text
        ) {
          res.write(`data: ${JSON.stringify({ type: 'delta', text: event.delta.text })}\n\n`);
        }
      }
    };

    try {
      try {
        await streamTurn(Boolean(previousInteractionId));
      } catch (firstErr) {
        const msg = firstErr instanceof Error ? firstErr.message : '';
        if (previousInteractionId && (msg.includes('404') || msg.includes('400') || msg.includes('NOT_FOUND'))) {
          await streamTurn(false);
        } else {
          throw firstErr;
        }
      }
      res.write(`data: ${JSON.stringify({ type: 'done' })}\n\n`);
      res.end();
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : 'Unable to reach Gemini AI.';
      const friendly =
        rawMsg.includes('PERMISSION_DENIED') || rawMsg.includes('API_KEY_INVALID') || rawMsg.includes('403')
          ? 'API key permission error. Check your API key in Settings > Secrets.'
          : rawMsg.includes('RESOURCE_EXHAUSTED') || rawMsg.includes('429')
          ? 'Rate limit or quota reached right now. Please try again in a moment.'
          : rawMsg;
      res.write(`data: ${JSON.stringify({ type: 'error', error: friendly })}\n\n`);
      res.end();
    }
  });

  app.get('/api/proxy', async (req: Request, res: Response) => {
    const rawUrl = typeof req.query.url === 'string' ? req.query.url : '';
    const validated = validateProxyTargetUrl(rawUrl);
    if (!validated.ok) {
      res.status(400).type('text/html').send(renderProxyErrorPage(validated.reason, rawUrl));
      return;
    }

    try {
      const { finalUrl, upstreamRes } = await fetchSafeWithRedirects(validated.url);
      const contentType = upstreamRes.headers.get('content-type') || 'application/octet-stream';

      const contentLengthHeader = Number(upstreamRes.headers.get('content-length') || 0);
      if (contentLengthHeader > MAX_PROXY_BYTES) {
        res
          .status(413)
          .type('text/html')
          .send(renderProxyErrorPage('Remote file exceeds 6 MB proxy size limit.', finalUrl));
        return;
      }

      const buf = Buffer.from(await upstreamRes.arrayBuffer());
      if (buf.byteLength > MAX_PROXY_BYTES) {
        res
          .status(413)
          .type('text/html')
          .send(renderProxyErrorPage('Remote response exceeded 6 MB proxy size limit.', finalUrl));
        return;
      }

      res.setHeader('Cache-Control', 'no-store');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Access-Control-Allow-Origin', '*');

      if (contentType.includes('text/html') || contentType.includes('application/xhtml+xml')) {
        const htmlText = buf.toString('utf8');
        const rewritten = rewriteHtmlForProxy(htmlText, finalUrl);
        res.status(upstreamRes.status).type('text/html; charset=utf-8').send(rewritten);
        return;
      }

      if (contentType.includes('text/css')) {
        const cssText = buf.toString('utf8');
        const rewrittenCss = rewriteCssUrls(cssText, finalUrl);
        res.status(upstreamRes.status).type('text/css; charset=utf-8').send(rewrittenCss);
        return;
      }

      res.status(upstreamRes.status).setHeader('Content-Type', contentType).send(buf);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to reach remote website.';
      res.status(502).type('text/html').send(renderProxyErrorPage(msg, rawUrl));
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    process.env.DISABLE_HMR = 'true';
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: 'spa',
    });

    app.get('/@vite/client', (_req: Request, res: Response) => {
      res.setHeader('Cache-Control', 'no-store');
      res.type('application/javascript; charset=utf-8').send(`
const sheetsMap = new Map();
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement('style');
    style.setAttribute('type', 'text/css');
    style.setAttribute('data-vite-dev-id', id);
    style.textContent = content;
    document.head.appendChild(style);
  } else {
    style.textContent = content;
  }
  sheetsMap.set(id, style);
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    document.head.removeChild(style);
    sheetsMap.delete(id);
  }
}
export function createHotContext() {
  const hot = {
    data: {},
    accept() {},
    acceptExports() {},
    dispose() {},
    prune() {},
    decline() {},
    invalidate() {},
    on() {},
    off() {},
    send() {},
  };
  return hot;
}
export function injectQuery(url) { return url; }
export class ErrorOverlay {}
`);
    });

    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
