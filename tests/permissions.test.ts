import { expect, test } from "bun:test"
import { sessionFileAccess } from "../index"

const location = { directory: "/project/subdir", project: { directory: "/project" } }
const call = { sessionID: "session", agent: "build", messageID: "message", id: "tool" }

test("files use the owning server's session and permission rules", async () => {
  const seen: any[] = []
  const signal = new AbortController().signal
  const access = sessionFileAccess({ location, permission: {
    assert: async (input: unknown, options: unknown) => { seen.push({ input, options }) },
  } }, { ...call, signal }, "inference.generate")
  await access.authorize("/project/sibling.txt")
  await access.authorize("/project-other/outside.txt")
  expect(seen.map(({ input }) => input.action)).toEqual(["read", "external_directory", "read"])
  expect(seen[1]).toEqual({
    input: {
      sessionID: "session", agent: "build", action: "external_directory",
      resources: ["/project-other/outside.txt"], save: ["/project-other/outside.txt"],
      source: { type: "tool", messageID: "message", id: "tool" },
      metadata: { tool: "inference.generate", purpose: "Read and upload supplied evidence" },
    },
    options: { signal },
  })
})

test("an absent permission API or an external-directory denial fails closed", async () => {
  await expect(sessionFileAccess({ location }, call).authorize("/project/file")).rejects.toThrow("permission.assert")
  const seen: string[] = []
  const access = sessionFileAccess({ location, permission: {
    assert: async ({ action }: { action: string }) => { seen.push(action); throw new Error("denied") },
  } }, call)
  await expect(access.authorize("/elsewhere/file")).rejects.toThrow("denied")
  expect(seen).toEqual(["external_directory"])
})
