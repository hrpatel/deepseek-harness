/**
 * Answering "which models can this provider serve?" for the configuration
 * surface's "fetch available models" action.
 *
 * Catalog mode answers an installed pi-ai route without network access.
 * Endpoint mode interrogates the endpoint instead; Fireworks uses its public
 * serverless management catalog there and merges known ids with the installed
 * metadata. A route the catalog does not describe always uses its endpoint.
 *
 * Neither path is a catalog refresh. Nothing here is stored: the request
 * carries a draft the user is still editing, and the reply is candidate
 * metadata the surface offers for adoption. `cordis.patch.yml` remains the only
 * thing that decides what a route serves.
 *
 * OpenAI-compatible, Anthropic Messages, and Gemini protocols are interrogated
 * through their native model-listing endpoints. The OpenAI and Anthropic parser
 * accepts the standard `data` array and the enriched `models` map some
 * compatible gateways expose; Gemini replies with its own `models` array.
 * Every other protocol reports that it cannot be interrogated so the surface
 * falls back to hand-entry rather than guessing its response fields.
 *
 * @module dsh-llm-pi-ai/discovery
 */

import { normalizeApiKey } from '@deepseek-ai/dsh-credentials'
import { INVALID_CREDENTIAL_CODE, LlmError } from '@deepseek-ai/dsh-llm'
import type { LlmDiscoveredModel, LlmModelDiscoveryOperation } from '@deepseek-ai/dsh-llm'
import { attributionHeaders } from '@deepseek-ai/dsh-llm'
import type { Api, Model } from '@earendil-works/pi-ai'
import { catalogModels, catalogProvider } from './catalog.ts'
import type { PiAiModality } from './catalog.ts'

/**
 * Protocols whose model listing this module can read. OpenAI protocols use
 * bearer auth at `GET {baseURL}/models`; Anthropic Messages uses `x-api-key`
 * and `anthropic-version` at its native `GET /v1/models`; Gemini uses
 * `x-goog-api-key` at `GET {baseURL}/models`. Azure is absent
 * despite its OpenAI lineage — it authenticates with an `api-key` header and
 * requires an `api-version` query — and Codex authenticates through OAuth;
 * guessing at either would report an authentication failure as a provider
 * with no models. pi-ai's remaining protocols are absent for the same reason.
 * The route protocol table in `provider.ts` may name a protocol absent here;
 * discovery reports it as unsupported.
 */
const LISTABLE_PROTOCOLS: ReadonlySet<string> = new Set([
  'anthropic-messages',
  'google-generative-ai',
  'openai-completions',
  'openai-responses',
])

/** Stable API version required by Anthropic's model-listing endpoint. */
const ANTHROPIC_VERSION = '2023-06-01'

/** Largest model-list page accepted by Anthropic's public endpoint; discovery reads one page and does not follow `has_more`. */
const ANTHROPIC_MODEL_LIMIT = 1000

/** Largest model-list page accepted by the Gemini API; discovery reads one page and does not follow `nextPageToken`. */
const GEMINI_MODEL_LIMIT = 1000

/** Fireworks' public serverless model catalog, whose management API is separate from its inference base URL. */
const FIREWORKS_MODEL_LISTING_URL = 'https://api.fireworks.ai/v1/accounts/fireworks/models'
  + '?filter=supports_serverless%3Dtrue&pageSize=200'

/** Fireworks' public router catalog. Readiness and public access are enforced on each returned entry. */
const FIREWORKS_ROUTER_LISTING_URL = 'https://api.fireworks.ai/v1/accounts/fireworks/routers?pageSize=200'

/** Fireworks' documented OpenAI Chat Completions base URL; the provider's catalog default serves Anthropic Messages. */
const FIREWORKS_OPENAI_BASE_URL = 'https://api.fireworks.ai/inference/v1'

/**
 * Endpoint replies larger than this are refused. The endpoint is whatever URL
 * the user typed, so the ceiling holds on the bytes actually read rather than
 * on the length the server claims — the same two-stage shape `dsh-web-fetch`
 * uses for its own caller-supplied URLs, except that a truncated model listing
 * is not parseable, so overflow rejects instead of truncating.
 */
const MAX_RESPONSE_BYTES = 4 * 1024 * 1024

/** A non-2xx listing response with its status retained for optional catalog handling. */
class DiscoveryResponseError extends LlmError {
  constructor(message: string, readonly status: number) {
    super(message, 'DISCOVERY_FAILED')
  }
}

/** Capacity fields nested by enriched model-directory replies. */
interface ListingLimit {
  context?: unknown
  output?: unknown
}

/** Per-route capacities OpenRouter nests under each entry. */
interface ListingTopProvider {
  max_completion_tokens?: unknown
}

/** One entry of a supported `GET /models` reply. */
interface ListingEntry {
  id?: unknown
  /** Common gateway extensions; absent from the official listings. */
  name?: unknown
  display_name?: unknown
  displayName?: unknown
  contextWindow?: unknown
  context_window?: unknown
  context_length?: unknown
  max_input_tokens?: unknown
  maxOutputTokens?: unknown
  max_tokens?: unknown
  max_output_tokens?: unknown
  maxTokens?: unknown
  limit?: ListingLimit | null
  top_provider?: ListingTopProvider | null
}

/** A positive integer field of a listing entry, or `undefined` when absent or unusable. */
function capacity(...candidates: readonly unknown[]): number | undefined {
  for (const candidate of candidates) {
    if (typeof candidate === 'number' && Number.isInteger(candidate) && candidate > 0) return candidate
  }
  return undefined
}

/** A non-empty string field of a listing entry, or `undefined`. */
function label(...candidates: readonly unknown[]): string | undefined {
  for (const candidate of candidates) {
    if (typeof candidate === 'string' && candidate.length > 0) return candidate
  }
  return undefined
}

/**
 * Join the endpoint base with the protocol's listing path. The base is
 * treated as a prefix rather than a URL to resolve against, so a deployment
 * path such as `https://gateway.example/openai/v1` keeps its segments instead
 * of losing them to `URL` resolution. OpenAI protocols list at
 * `{baseURL}/models`, and Gemini at `{baseURL}/models` with a page size,
 * because its `baseURL` already carries the API version. Anthropic lists at
 * `{root}/v1/models`, where the root is the base without trailing slashes and
 * without one trailing `/v1` segment: gateway documentation publishes both
 * spellings of the same root. Only this listing URL normalizes that segment;
 * model requests receive the configured `baseURL` unchanged.
 */
function listingUrl(baseURL: string, api: string): string {
  const base = baseURL.replace(/\/+$/, '')
  if (api === 'google-generative-ai') return `${base}/models?pageSize=${String(GEMINI_MODEL_LIMIT)}`
  if (api !== 'anthropic-messages') return `${base}/models`
  const root = base.endsWith('/v1') ? base.slice(0, -3) : base
  return `${root}/v1/models?limit=${String(ANTHROPIC_MODEL_LIMIT)}`
}

/**
 * Read a reply body, refusing one that outgrows the ceiling. A declared length
 * is checked first so an honest server is turned away without transferring
 * anything; the accumulated total is what actually enforces the bound, because
 * a server that under-declares (or streams) tells us nothing up front.
 */
async function readBounded(response: Response, url: string): Promise<string> {
  const oversized = (): LlmError =>
    new LlmError(`${url} answered with more than ${MAX_RESPONSE_BYTES} bytes`, 'DISCOVERY_FAILED')
  const declared = Number(response.headers.get('content-length') ?? Number.NaN)
  if (Number.isFinite(declared) && declared > MAX_RESPONSE_BYTES) {
    await response.body?.cancel()
    throw oversized()
  }
  /* v8 ignore next -- fetch always exposes a body stream on a 2xx Response; the null guard is defensive. */
  if (response.body === null) return ''
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.byteLength
      if (total > MAX_RESPONSE_BYTES) throw oversized()
      chunks.push(value)
    }
  } finally {
    /* v8 ignore next 4 -- cancel() after a completed or abandoned read settles without rejecting; unobserved best-effort cleanup. */
    await reader.cancel().catch(() => {
      // Cancel after a drained read, or after this function walked away from
      // an oversized one, is cleanup; the reply is already decided either way.
    })
  }
  const body = new Uint8Array(total)
  let offset = 0
  for (const chunk of chunks) {
    body.set(chunk, offset)
    offset += chunk.byteLength
  }
  return new TextDecoder().decode(body)
}

/**
 * Read one supported model-listing reply. The standard `data` array takes
 * precedence when both supported formats are present. An enriched `models`
 * map uses each property key as the endpoint-facing id; its nested `id` is
 * only a fallback for an empty key because gateways may put a canonical model
 * identity there instead of the alias they accept on requests. Only
 * object-valued map entries are models; primitive properties are ignored
 * because they may be directory metadata rather than model records.
 *
 * Entries without a usable id are skipped rather than failing the whole
 * interrogation: a single malformed row should not deny the user the rest of
 * a working endpoint's catalog. Missing names fall back to the adopted id so
 * the Web form receives a complete human-readable row.
 */
function readListing(body: unknown): LlmDiscoveredModel[] {
  const listing = body as { data?: unknown; models?: unknown } | null
  const data = listing?.data
  let listed: { readonly key?: string; readonly raw: unknown }[]
  if (Array.isArray(data)) {
    const rows = data as readonly unknown[]
    listed = rows.map(raw => ({ raw }))
  } else {
    const models = listing?.models
    if (models === null || typeof models !== 'object' || Array.isArray(models)) {
      throw new LlmError(
        'the endpoint\'s model listing has neither a "data" array nor a "models" object; '
        + 'enter this provider\'s models by hand',
        'DISCOVERY_FAILED',
      )
    }
    listed = Object.entries(models as Record<string, unknown>)
      .filter(([, raw]) => raw !== null && typeof raw === 'object' && !Array.isArray(raw))
      .map(([key, raw]) => ({ key, raw }))
  }
  const models: LlmDiscoveredModel[] = []
  for (const { key, raw } of listed) {
    const entry = raw as ListingEntry | null
    const id = label(key, entry?.id)
    if (id === undefined) continue
    const name = label(entry?.name, entry?.display_name, entry?.displayName) ?? id
    const contextWindow = capacity(
      entry?.contextWindow,
      entry?.context_window,
      entry?.context_length,
      entry?.max_input_tokens,
      entry?.limit?.context,
    )
    const maxTokens = capacity(
      entry?.maxOutputTokens,
      entry?.max_output_tokens,
      entry?.maxTokens,
      entry?.max_tokens,
      entry?.limit?.output,
      entry?.top_provider?.max_completion_tokens,
    )
    models.push({
      id,
      name,
      ...contextWindow === undefined ? {} : { contextWindow },
      ...maxTokens === undefined ? {} : { maxTokens },
    })
  }
  return models
}

/** One entry of a Gemini `GET /models` reply. */
interface GeminiListingEntry {
  name?: unknown
  displayName?: unknown
  inputTokenLimit?: unknown
  outputTokenLimit?: unknown
  supportedGenerationMethods?: unknown
}

/**
 * Read a Gemini model-listing reply. Each entry's `name` is a resource name
 * such as `models/gemini-2.5-pro`; the request id is that name without the
 * `models/` prefix, because pi-ai's Gemini protocol sends the bare id. Entries
 * that declare generation methods without `generateContent`, such as embedding
 * models, cannot serve a conversation and are skipped.
 */
function readGeminiListing(body: unknown): LlmDiscoveredModel[] {
  const listed = (body as { models?: unknown } | null)?.models
  if (!Array.isArray(listed)) {
    throw new LlmError(
      'the endpoint\'s model listing has no "models" array; enter this provider\'s models by hand',
      'DISCOVERY_FAILED',
    )
  }
  const models: LlmDiscoveredModel[] = []
  for (const raw of listed) {
    const entry = raw as GeminiListingEntry | null
    const methods = entry?.supportedGenerationMethods
    if (Array.isArray(methods) && !methods.includes('generateContent')) continue
    const id = label(entry?.name)?.replace(/^models\//, '')
    if (id === undefined || id.length === 0) continue
    const contextWindow = capacity(entry?.inputTokenLimit)
    const maxTokens = capacity(entry?.outputTokenLimit)
    models.push({
      id,
      name: label(entry?.displayName) ?? id,
      ...contextWindow === undefined ? {} : { contextWindow },
      ...maxTokens === undefined ? {} : { maxTokens },
    })
  }
  return models
}

/** One entry of a Fireworks public model-listing reply. */
interface FireworksListingEntry {
  name?: unknown
  kind?: unknown
  displayName?: unknown
  contextLength?: unknown
  supportsImageInput?: unknown
  serverlessModes?: unknown
}

/** One entry of a Fireworks public router-listing reply. */
interface FireworksRouterEntry {
  name?: unknown
  displayName?: unknown
  model?: unknown
  public?: unknown
  state?: unknown
}

/** Capacity and modality facts a router can inherit from its linked model. */
interface FireworksFallbackMetadata {
  contextWindow?: number
  maxTokens?: number
  inputModalities: readonly PiAiModality[]
}

/** Build one candidate, preferring an installed id's protocol and endpoint over a linked model's capacities. */
function fireworksCandidate(
  id: string,
  name: string,
  known: Model<Api> | undefined,
  fallback: FireworksFallbackMetadata,
): LlmDiscoveredModel {
  const contextWindow = known?.contextWindow ?? fallback.contextWindow
  const maxTokens = known?.maxTokens ?? fallback.maxTokens
  return {
    id,
    name,
    ...contextWindow === undefined ? {} : { contextWindow },
    ...maxTokens === undefined ? {} : { maxTokens },
    inputModalities: known?.input ?? fallback.inputModalities,
    api: known?.api ?? 'openai-completions',
    baseURL: known?.baseUrl ?? FIREWORKS_OPENAI_BASE_URL,
  }
}

/** Capacity and modality facts disclosed by one Fireworks model entry. */
function fireworksModelMetadata(entry: FireworksListingEntry): FireworksFallbackMetadata {
  const contextWindow = capacity(entry.contextLength)
  return {
    ...contextWindow === undefined ? {} : { contextWindow },
    inputModalities: entry.supportsImageInput === true ? ['text', 'image'] : ['text'],
  }
}

/**
 * Read Fireworks' public serverless catalog. Both a base model resource and
 * every serverless usage identifier are callable ids; the latter includes
 * public routers. Known ids retain the installed catalog's richer metadata,
 * while new ids use Fireworks' documented OpenAI Chat Completions endpoint.
 */
function readFireworksModels(
  listed: readonly unknown[],
  installed: ReadonlyMap<string, Model<Api>>,
  discovered: Map<string, LlmDiscoveredModel>,
): Map<string, FireworksListingEntry> {
  const routerParents = new Map<string, FireworksListingEntry>()
  for (const raw of listed) {
    const entry = raw as FireworksListingEntry | null
    // The public catalog mixes chat models with embedding and reranking
    // endpoints. Both of the latter use EMBEDDING_MODEL and cannot serve a
    // Harness conversation, regardless of their other conversation fields.
    if (entry?.kind === 'EMBEDDING_MODEL') continue
    const name = label(entry?.name)
    if (name === undefined) continue
    const ids = new Set([name])
    if (Array.isArray(entry?.serverlessModes)) {
      for (const rawMode of entry.serverlessModes as readonly unknown[]) {
        const mode = rawMode as { usageIdentifier?: unknown } | null
        const id = label(mode?.usageIdentifier)
        if (id !== undefined) {
          routerParents.set(id, entry)
          // A router reference supplies metadata only. The router catalog's
          // public/READY check, or the installed-router fallback, decides
          // whether that router becomes a candidate.
          if (!id.startsWith('accounts/fireworks/routers/')) ids.add(id)
        }
      }
    }
    for (const id of ids) {
      const known = installed.get(id)
      discovered.set(id, fireworksCandidate(
        id,
        label(entry?.displayName) ?? known?.name ?? id,
        known,
        fireworksModelMetadata(entry),
      ))
    }
  }
  return routerParents
}

/** Add ready public routers, joining metadata through a single-region model or a serverless usage identifier. */
function readFireworksRouters(
  listed: readonly unknown[],
  installed: ReadonlyMap<string, Model<Api>>,
  models: ReadonlyMap<string, FireworksListingEntry>,
  routerParents: ReadonlyMap<string, FireworksListingEntry>,
  discovered: Map<string, LlmDiscoveredModel>,
): void {
  for (const raw of listed) {
    const entry = raw as FireworksRouterEntry | null
    if (entry?.public !== true || entry.state !== 'READY') continue
    const id = label(entry.name)
    if (id === undefined) continue
    const parentName = label(entry.model)
    const parent = parentName === undefined ? routerParents.get(id) : models.get(parentName)
    const fallback: FireworksFallbackMetadata = parent === undefined
      ? { inputModalities: ['text'] as const }
      : fireworksModelMetadata(parent)
    const installedParent = parentName === undefined ? undefined : installed.get(parentName)
    if (installedParent !== undefined) {
      fallback.contextWindow = installedParent.contextWindow
      fallback.maxTokens = installedParent.maxTokens
      fallback.inputModalities = [...installedParent.input]
    }
    const known = installed.get(id)
    discovered.set(id, fireworksCandidate(id, label(entry.displayName) ?? known?.name ?? id, known, fallback))
  }
}

/** Read every page of one Fireworks management collection, rejecting a repeated continuation token. */
async function readFireworksPages(
  fetchJson: (url: string) => Promise<unknown>,
  url: string,
  collection: 'models' | 'routers',
): Promise<readonly unknown[]> {
  const entries: unknown[] = []
  const seenTokens = new Set<string>()
  let pageToken: string | undefined
  for (;;) {
    const pageUrl = pageToken === undefined ? url : `${url}&pageToken=${encodeURIComponent(pageToken)}`
    const body = await fetchJson(pageUrl)
    const listed = (body as Record<string, unknown> | null)?.[collection]
    if (!Array.isArray(listed)) {
      throw new LlmError(
        `Fireworks' listing has no "${collection}" array; enter this provider's models by hand`,
        'DISCOVERY_FAILED',
      )
    }
    entries.push(...listed as readonly unknown[])
    pageToken = label((body as { nextPageToken?: unknown } | null)?.nextPageToken)
    if (pageToken === undefined) return entries
    if (seenTokens.has(pageToken)) {
      throw new LlmError(`Fireworks' ${collection} listing repeated its nextPageToken`, 'DISCOVERY_FAILED')
    }
    seenTokens.add(pageToken)
  }
}

/** Read the complete Fireworks chat-model and public-router catalogs. */
async function readFireworksCatalog(fetchJson: (url: string) => Promise<unknown>): Promise<LlmDiscoveredModel[]> {
  const installed = catalogModels('fireworks')
  const discovered = new Map<string, LlmDiscoveredModel>()
  const listedModels = await readFireworksPages(fetchJson, FIREWORKS_MODEL_LISTING_URL, 'models')
  const routerParents = readFireworksModels(listedModels, installed, discovered)
  const models = new Map<string, FireworksListingEntry>()
  for (const raw of listedModels) {
    const entry = raw as FireworksListingEntry | null
    const id = label(entry?.name)
    if (id !== undefined) models.set(id, entry)
  }
  try {
    const listedRouters = await readFireworksPages(fetchJson, FIREWORKS_ROUTER_LISTING_URL, 'routers')
    readFireworksRouters(listedRouters, installed, models, routerParents, discovered)
  } catch (error: unknown) {
    // Public models are listable with credentials that cannot enumerate the
    // router collection. That supplemental read must not discard the installed
    // routers or the live models that already succeeded.
    if (!(error instanceof DiscoveryResponseError) || error.status !== 403) throw error
    for (const model of installed.values()) {
      if (!model.id.startsWith('accounts/fireworks/routers/') || discovered.has(model.id)) continue
      discovered.set(model.id, fireworksCandidate(model.id, model.name, model, { inputModalities: [] }))
    }
  }
  return [...discovered.values()]
}

/**
 * Accept one probe key, or refuse it before the header is built. Without this
 * the `fetch` below would throw a ByteString `TypeError` that this function's
 * catch reports as `could not reach <url>` — blaming the network for a local,
 * deterministic fault.
 * @param raw - the key typed into the form or read from storage.
 * @returns the trimmed, usable key.
 */
function usableProbeKey(raw: string): string {
  const checked = normalizeApiKey(raw)
  if (checked.ok) return checked.value
  throw new LlmError(
    checked.reason === 'empty'
      ? 'this provider\'s API key is blank; enter it on the Models page, or clear it to probe unauthenticated'
      : 'this provider\'s API key contains characters no HTTP header can carry; paste the raw key only',
    INVALID_CREDENTIAL_CODE,
  )
}

/** Host-owned profile inputs that a configuration draft deliberately omits. */
export interface StoredModelDiscoveryProfile {
  /** Deployment headers configured on the named route. */
  readonly headers: Readonly<Record<string, string>> | undefined
  /** Resolve the named route's credential only when the draft carries none. */
  readonly resolveApiKey: () => Promise<string | undefined>
}

/**
 * Interrogate one draft provider endpoint for the models it advertises.
 * @param request - the endpoint, protocol, and one-shot credential to use.
 * @param storedProfile - Host-owned headers and lazy credential resolution for
 *   the named route. It is read only on the path that reaches the network; the
 *   credential is resolved only when the draft carries none.
 * @returns the advertised models in endpoint order.
 * @throws LlmError when the protocol has no readable listing, the endpoint
 *   refuses or fails the request, or the reply is not a model listing.
 */
export async function discoverModels(
  request: LlmModelDiscoveryOperation,
  storedProfile?: () => StoredModelDiscoveryProfile | undefined,
): Promise<readonly LlmDiscoveredModel[]> {
  // A catalog route already has its answer, and a better one: the installed
  // entries carry context windows and output caps no listing endpoint reports.
  if (request.provider !== undefined && request.source !== 'endpoint') {
    const installed = catalogModels(request.provider)
    if (installed.size > 0) {
      return [...installed.values()].map(model => ({
        id: model.id,
        name: model.name,
        contextWindow: model.contextWindow,
        maxTokens: model.maxTokens,
        inputModalities: [...model.input],
        api: model.api,
        baseURL: model.baseUrl,
      }))
    }
  }
  const baseURL = request.baseURL ?? catalogProvider(request.provider ?? '')?.baseUrl
  if (baseURL === undefined || baseURL.length === 0) {
    throw new LlmError(
      `pi-ai ships no catalog for provider "${request.provider ?? ''}", so its models can only come from its`
      + " endpoint; set a baseURL, or enter this provider's models by hand",
      'DISCOVERY_FAILED',
    )
  }
  // A draft that has not chosen a protocol yet is asked as OpenAI Chat
  // Completions: it is the shape a gateway is overwhelmingly likely to speak,
  // and the alternative — refusing until the field is filled — would withhold
  // the action from the case it exists for. The cost is a misdirected message
  // when the endpoint speaks something else (an Anthropic gateway answers 401,
  // which reads as a credential problem), and hand-entry remains the way out.
  const liveFireworks = request.provider === 'fireworks' && request.source === 'endpoint'
    && baseURL === catalogProvider('fireworks')?.baseUrl
  // The management catalog always uses bearer auth, independently of the
  // inference protocol a route or an individual model uses.
  const api = liveFireworks ? 'openai-completions' : request.api ?? 'openai-completions'
  if (!LISTABLE_PROTOCOLS.has(api)) {
    throw new LlmError(
      `pi-ai protocol "${api}" has no model listing this build can read; enter this provider's models by hand`,
      'DISCOVERY_UNSUPPORTED',
    )
  }
  const url = liveFireworks ? FIREWORKS_MODEL_LISTING_URL : listingUrl(baseURL, api)
  // A key typed into the form wins: it may replace the stored key that is
  // failing. The stored profile is asked past the catalog and protocol checks,
  // and its credential resolver remains lazy so a typed key cannot fail over a
  // stored credential it supersedes. A route may still authenticate through a
  // deployment-owned Authorization header when neither key exists.
  const stored = storedProfile?.()
  const supplied = request.apiKey ?? await stored?.resolveApiKey()
  const apiKey = supplied === undefined ? undefined : usableProbeKey(supplied)
  const fetchJson = async (listing: string): Promise<unknown> => {
    let response: Response
    try {
      const headers = new Headers(stored?.headers === undefined ? undefined : Object.entries(stored.headers))
      headers.set('accept', 'application/json')
      if (api === 'anthropic-messages') {
        headers.set('anthropic-version', ANTHROPIC_VERSION)
        if (apiKey !== undefined) headers.set('x-api-key', apiKey)
      } else if (api === 'google-generative-ai') {
        if (apiKey !== undefined) headers.set('x-goog-api-key', apiKey)
      } else if (apiKey !== undefined) {
        headers.set('authorization', `Bearer ${apiKey}`)
      }
      for (const [name, value] of Object.entries(attributionHeaders())) headers.set(name, value)
      response = await fetch(listing, {
        method: 'GET',
        headers,
        ...request.signal === undefined ? {} : { signal: request.signal },
      })
    } catch (error: unknown) {
      if (request.signal?.aborted) {
        throw new LlmError('model discovery aborted by caller', 'ABORTED', { cause: error })
      }
      throw new LlmError(`could not reach ${listing}`, 'DISCOVERY_FAILED', { cause: error })
    }
    if (!response.ok) {
      throw new DiscoveryResponseError(
        `${listing} answered ${response.status}${response.status === 401 || response.status === 403 ? '; check the API key' : ''}`,
        response.status,
      )
    }
    let text: string
    try {
      text = await readBounded(response, listing)
    } catch (error: unknown) {
      if (request.signal?.aborted) {
        throw new LlmError('model discovery aborted by caller', 'ABORTED', { cause: error })
      }
      throw error
    }
    try {
      return JSON.parse(text) as unknown
    } catch (error: unknown) {
      throw new LlmError(`${listing} did not answer with JSON`, 'DISCOVERY_FAILED', { cause: error })
    }
  }
  if (liveFireworks) return readFireworksCatalog(fetchJson)
  const body = await fetchJson(url)
  return api === 'google-generative-ai' ? readGeminiListing(body) : readListing(body)
}
