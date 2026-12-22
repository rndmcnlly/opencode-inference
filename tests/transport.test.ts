import { expect, test } from "bun:test"
import * as sdk from "tinfoil"
import { connectTinfoil, generateResult, TINFOIL_BASE } from "../index.ts"

const mount = "https://proxy.example/sealed"
const baseURL = `${mount}/v1/`
const sentinel = "https://unencrypted.opencode-tinfoil.invalid/"

test("direct discovery binds decisions to the verified host; proxy binds both relays and the chat path", async () => {
  const seen: any[] = []
  let digest = "first"
  const fake = { ...sdk, RouterHTTPClient: { create: async (options: any) => {
    seen.push(options)
    return {
      baseURL: options.transport.proxyURL ? `${mount}/` : "https://chosen.example/",
      fetch: async (url: URL) => { seen.push(url.href); return Response.json({}) },
      currentVerification: () => ({ metadata: { host: "chosen.example", verifiedAt: new Date(0) },
        verifiedFacts: { toJSON: () => ({ config_repo: "repo", code_digest: digest, enclave_measurement: { platform: "sev-snp", launch: "ab" } }) } }),
    }
  } } } as unknown as typeof sdk
  const secure = await connectTinfoil({ transport: "tls" }, fake)
  const response = await secure(`${TINFOIL_BASE}decisions`, { method: "POST", body: "{}" })
  expect(seen[0].transport).toEqual({ kind: "ehbp" })
  expect(seen[1]).toBe("https://chosen.example/v1/decisions")
  digest = "second"
  expect(secure.attestation!(response).releaseDigest).toBe("first")
  expect(secure.attestation!(response).codeFingerprint).toBeUndefined()
  const proxy = await connectTinfoil({ baseURL, attestationBundleURL: mount }, fake)
  await proxy(`${baseURL}chat/completions`, { method: "POST", body: "{}" })
  expect(seen[2]).toMatchObject({ transport: { kind: "ehbp", proxyURL: mount }, fetchAttestation: expect.any(Function), fetchRouterAttestation: expect.any(Function) })
  expect(seen[3]).toBe(`${baseURL}chat/completions`)
  await expect(connectTinfoil({ baseURL, proxyURL: "https://elsewhere.example" }, fake)).rejects.toThrow("proxyURL")
})

test("V2 host-package marker keeps sessionless text off ordinary fetch and off the sentinel", async () => {
  const entry = { id: "m", modelID: "m", providerID: "private", package: "@opencode/ai/providers/openai-compatible",
    settings: { apiKey: "test", baseURL: sentinel, tinfoil: { baseURL, proxyURL: mount } } }
  let sent = ""
  const result = await generateResult({ paths: [], question: "test", model: "private/m" }, {
    registry: { list: async () => [entry], defaultModel: async () => undefined },
    generateText: async () => { throw new Error("unexpected sessionless generation") },
    fetch: (async () => { throw new Error("unexpected ordinary fetch") }) as any,
    secureFetch: async settings => {
      expect(settings).toEqual(entry.settings.tinfoil)
      return (async (url: string) => { sent = url; return Response.json({ choices: [{ message: { content: "ok" }, finish_reason: "stop" }] }) }) as any
    },
  })
  expect(sent).toBe(`${baseURL}chat/completions`)
  expect(result.answer).toBe("ok")
})
