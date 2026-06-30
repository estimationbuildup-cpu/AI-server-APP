import cors from "cors";
import dotenv from "dotenv";
import express from "express";
import multer from "multer";
import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import crypto from "node:crypto";

dotenv.config();

const app = express();
const port = Number(process.env.PORT || 8787);
const apiKey = (process.env.OPENAI_API_KEY || "").trim();
const appToken = (process.env.JARVIS_APP_TOKEN || "").trim();
const chatModel = (process.env.OPENAI_CHAT_MODEL || "gpt-5-mini").trim();
const transcribeModel = (process.env.OPENAI_TRANSCRIBE_MODEL || "gpt-4o-transcribe").trim();
const ttsModel = (process.env.OPENAI_TTS_MODEL || "gpt-4o-mini-tts").trim();
const openAiBaseUrl = (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").trim().replace(/\/+$/, "");
const uploadDir = path.join(os.tmpdir(), "jarvis-ai-uploads");
await fs.mkdir(uploadDir, { recursive: true });

const upload = multer({
  dest: uploadDir,
  limits: { fileSize: 25 * 1024 * 1024, files: 1 }
});

app.disable("x-powered-by");
app.use(cors());
app.use(express.json({ limit: "4mb" }));

app.get("/health", (_req, res) => {
  const ready = Boolean(
    apiKey && apiKey !== "sk-your-key-here" &&
    appToken && appToken !== "replace-with-a-long-random-token"
  );
  res.status(ready ? 200 : 503).json({
    ok: ready,
    service: "Jarvis Private AI Server",
    chatModel,
    transcribeModel,
    ttsModel,
    message: ready ? "ready" : "OPENAI_API_KEY or JARVIS_APP_TOKEN is missing"
  });
});

app.use((req, res, next) => {
  if (!appToken || appToken === "replace-with-a-long-random-token") {
    return res.status(503).json({ error: "JARVIS_APP_TOKEN is not configured on the server." });
  }
  const supplied = String(req.get("x-jarvis-token") || "").trim();
  if (!secureTokenEquals(supplied, appToken)) {
    return res.status(401).json({ error: "Unauthorized Jarvis client." });
  }
  next();
});

app.post("/v1/transcribe", upload.single("audio"), async (req, res) => {
  const uploadedPath = req.file?.path;
  try {
    requireApiKey();
    if (!req.file || !uploadedPath) {
      return res.status(400).json({ error: "No audio file was uploaded." });
    }

    const bytes = await fs.readFile(uploadedPath);
    const form = new FormData();
    form.append("file", new Blob([bytes], { type: req.file.mimetype || "audio/mp4" }), req.file.originalname || "voice.m4a");
    form.append("model", transcribeModel);
    if (typeof req.body?.language === "string" && req.body.language.trim()) {
      form.append("language", req.body.language.trim());
    }
    form.append(
      "prompt",
      "The speaker is a UAE glass and aluminum site engineer. Vocabulary may include Jarvis, villa number, site, client, glass, double glass, powder coating, aluminum, accessories, measurement, fabrication, production, delivery, installation, sliding door, folding door, telescopic sliding, pocket door, quotation, deadline, supplier, and follow-up. Preserve numbers, names, phone numbers, and villa references carefully."
    );
    form.append("response_format", "json");

    const openAiResponse = await fetch(openAiUrl("/audio/transcriptions"), {
      method: "POST",
      headers: { Authorization: `Bearer ${apiKey}` },
      body: form
    });
    const payload = await readJsonOrText(openAiResponse);
    if (!openAiResponse.ok) throw openAiError(openAiResponse.status, payload);

    const text = typeof payload === "object" && payload !== null ? String(payload.text || "").trim() : String(payload).trim();
    if (!text) throw new Error("The transcription service returned no text.");
    res.json({ text });
  } catch (error) {
    sendError(res, error);
  } finally {
    if (uploadedPath) await fs.rm(uploadedPath, { force: true }).catch(() => {});
  }
});

app.post("/v1/assistant", async (req, res) => {
  try {
    requireApiKey();
    const message = String(req.body?.message || "").trim().slice(0, 12000);
    if (!message) return res.status(400).json({ error: "Message is required." });

    const userName = (String(req.body?.userName || "Sameer").trim() || "Sameer").slice(0, 100);
    const requestedTimeZone = (String(req.body?.timeZone || "Asia/Dubai").trim() || "Asia/Dubai").slice(0, 100);
    const timeZone = isValidTimeZone(requestedTimeZone) ? requestedTimeZone : "Asia/Dubai";
    const memoryContext = req.body?.memoryContext && typeof req.body.memoryContext === "object"
      ? req.body.memoryContext
      : {};
    const history = Array.isArray(req.body?.history)
      ? req.body.history.slice(-18).map(item => ({
          role: String(item?.role || "user").toLowerCase() === "assistant" ? "assistant" : "user",
          text: String(item?.text || "").slice(0, 6000),
          timestamp: Number(item?.timestamp || 0)
        })).filter(item => item.text.trim())
      : [];
    const now = new Date();
    const localDateTime = new Intl.DateTimeFormat("en-GB", {
      timeZone,
      dateStyle: "full",
      timeStyle: "long"
    }).format(now);

    const instructions = buildAssistantInstructions({ userName, timeZone, localDateTime, nowMs: now.getTime() });
    const userPayload = {
      currentMessage: message,
      recentConversation: history,
      localMemoryDatabase: memoryContext
    };

    const requestBody = {
      model: chatModel,
      store: false,
      instructions,
      input: [
        {
          role: "user",
          content: [
            {
              type: "input_text",
              text: JSON.stringify(userPayload)
            }
          ]
        }
      ],
      text: {
        format: buildAssistantResponseFormat()
      },
      max_output_tokens: 1800
    };

    let { response: openAiResponse, payload } = await requestOpenAiResponse(requestBody);
    if (!openAiResponse.ok && openAiResponse.status === 400) {
      // Compatibility fallback for a user-selected model that does not support JSON Schema.
      requestBody.text.format = { type: "json_object" };
      ({ response: openAiResponse, payload } = await requestOpenAiResponse(requestBody));
    }
    if (!openAiResponse.ok) throw openAiError(openAiResponse.status, payload);

    const outputText = extractOutputText(payload);
    if (!outputText) throw new Error("The AI returned no reply.");
    const parsed = parseAssistantJson(outputText);
    res.json(parsed);
  } catch (error) {
    sendError(res, error);
  }
});

app.post("/v1/speech", async (req, res) => {
  try {
    requireApiKey();
    const text = String(req.body?.text || "").trim();
    if (!text) return res.status(400).json({ error: "Text is required." });

    const allowedVoices = new Set([
      "alloy", "ash", "ballad", "coral", "echo", "fable", "nova",
      "onyx", "sage", "shimmer", "verse", "marin", "cedar"
    ]);
    const requestedVoice = String(req.body?.voice || "cedar").trim().toLowerCase();
    const voice = allowedVoices.has(requestedVoice) ? requestedVoice : "cedar";
    const instructions = String(req.body?.instructions || "").trim().slice(0, 1500) ||
      "Speak as a calm, polished, original personal AI assistant with natural pacing and clear pronunciation.";

    const openAiResponse = await fetch(openAiUrl("/audio/speech"), {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: ttsModel,
        voice,
        input: text.slice(0, 6000),
        instructions,
        response_format: "aac"
      })
    });

    if (!openAiResponse.ok) {
      const payload = await readJsonOrText(openAiResponse);
      throw openAiError(openAiResponse.status, payload);
    }
    const audio = Buffer.from(await openAiResponse.arrayBuffer());
    if (!audio.length) throw new Error("The speech service returned empty audio.");
    res.setHeader("Content-Type", "audio/aac");
    res.setHeader("Cache-Control", "no-store");
    res.send(audio);
  } catch (error) {
    sendError(res, error);
  }
});

app.use((error, _req, res, _next) => {
  if (error instanceof multer.MulterError) {
    return res.status(400).json({ error: error.message });
  }
  sendError(res, error);
});

app.listen(port, "0.0.0.0", () => {
  console.log(`Jarvis AI server listening on http://0.0.0.0:${port}`);
  console.log(`Health check: http://localhost:${port}/health`);
  if (!apiKey || apiKey === "sk-your-key-here") {
    console.warn("OPENAI_API_KEY is not configured.");
  }
  if (!appToken || appToken === "replace-with-a-long-random-token") {
    console.warn("JARVIS_APP_TOKEN is not configured.");
  }
});

function secureTokenEquals(left, right) {
  const leftBuffer = Buffer.from(left);
  const rightBuffer = Buffer.from(right);
  return leftBuffer.length === rightBuffer.length && crypto.timingSafeEqual(leftBuffer, rightBuffer);
}

function openAiUrl(pathname) {
  return `${openAiBaseUrl}${pathname.startsWith("/") ? pathname : `/${pathname}`}`;
}

function isValidTimeZone(value) {
  try {
    Intl.DateTimeFormat(undefined, { timeZone: value });
    return true;
  } catch {
    return false;
  }
}

function buildAssistantResponseFormat() {
  const nullableString = { type: ["string", "null"] };
  const nullableInteger = { type: ["integer", "null"] };
  const payloadProperties = {
    site_id: nullableInteger,
    site_name: nullableString,
    villa_no: nullableString,
    location: nullableString,
    client_name: nullableString,
    phone: nullableString,
    status: nullableString,
    priority: nullableString,
    notes: nullableString,
    notice_id: nullableInteger,
    title: nullableString,
    details: nullableString,
    deadline_at: nullableInteger,
    remind_at: nullableInteger,
    completed: { type: ["boolean", "null"] },
    material_id: nullableInteger,
    category: nullableString,
    supplier: nullableString,
    expected_at: nullableInteger,
    memory_type: nullableString,
    content: nullableString
  };

  return {
    type: "json_schema",
    name: "jarvis_assistant_reply",
    strict: false,
    schema: {
      type: "object",
      additionalProperties: false,
      required: ["reply", "intent", "shouldContinue", "actions"],
      properties: {
        reply: { type: "string" },
        intent: { type: "string" },
        shouldContinue: { type: "boolean" },
        actions: {
          type: "array",
          maxItems: 8,
          items: {
            type: "object",
            additionalProperties: false,
            required: ["type", "payload"],
            properties: {
              type: {
                type: "string",
                enum: [
                  "CREATE_SITE", "UPDATE_SITE", "CREATE_NOTICE", "UPDATE_NOTICE",
                  "COMPLETE_NOTICE", "CREATE_MATERIAL", "UPDATE_MATERIAL",
                  "SAVE_MEMORY", "NONE"
                ]
              },
              payload: {
                type: "object",
                additionalProperties: false,
                properties: payloadProperties
              }
            }
          }
        }
      }
    }
  };
}

async function requestOpenAiResponse(requestBody) {
  const response = await fetch(openAiUrl("/responses"), {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify(requestBody)
  });
  return { response, payload: await readJsonOrText(response) };
}

function buildAssistantInstructions({ userName, timeZone, localDateTime, nowMs }) {
  return `
You are Jarvis, an original personal site-engineering assistant for ${userName}. You are not an imitation of any actor, real person, or copyrighted character.

CURRENT TIME
- Local date and time: ${localDateTime}
- IANA time zone: ${timeZone}
- Current Unix epoch milliseconds: ${nowMs}

PRIMARY BEHAVIOR
- Have a natural multi-turn conversation. Remember and use the recent conversation supplied in the user payload.
- Answer general questions as well as site-engineering questions.
- Be concise when speaking, but give enough detail to be useful.
- You may ask any sensible follow-up question needed to understand the request.
- When information required for a database action is missing or ambiguous, ask exactly one focused question and return no action yet.
- Never invent a site, villa number, client, phone number, deadline, supplier, status, or database ID.
- Use localMemoryDatabase as the authoritative source for existing site information.
- When the user asks what is urgent, pending, delayed, due, or happening at a site, summarize the relevant records from localMemoryDatabase.
- If the user corrects you, accept the correction and use it in the next response.
- If the user says stop, goodbye, that's all, or similar, set shouldContinue to false. Otherwise set it to true.

DATABASE ACTIONS
Only create actions when the user clearly asks to remember, save, add, update, mark, complete, or change something, or clearly states a factual work update that should be retained.
Supported action types:
- CREATE_SITE
- UPDATE_SITE
- CREATE_NOTICE
- UPDATE_NOTICE
- COMPLETE_NOTICE
- CREATE_MATERIAL
- UPDATE_MATERIAL
- SAVE_MEMORY
- NONE

Use existing numeric IDs from localMemoryDatabase whenever available. Dates in action payloads must be Unix epoch milliseconds. Resolve relative dates from CURRENT TIME. If a relative date is ambiguous, ask a question rather than guessing.

Payload fields you may use:
- Site: site_id, site_name, villa_no, location, client_name, phone, status, priority, notes
- Notice: notice_id, site_id, site_name, title, details, deadline_at, remind_at, priority, completed
- Material: material_id, site_id, site_name, category, status, supplier, expected_at, notes
- Memory: site_id, site_name, memory_type, content

RESPONSE FORMAT
Return only valid JSON, with no markdown and no text outside the JSON object:
{
  "reply": "Natural spoken response to the user",
  "intent": "SHORT_UPPERCASE_INTENT",
  "shouldContinue": true,
  "actions": [
    {
      "type": "ONE_SUPPORTED_ACTION_TYPE",
      "payload": {}
    }
  ]
}
Use an empty actions array when no database change is required.
`.trim();
}

function parseAssistantJson(text) {
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start >= 0 && end > start) parsed = JSON.parse(text.slice(start, end + 1));
    else parsed = { reply: text, intent: "GENERAL", shouldContinue: true, actions: [] };
  }

  const reply = String(parsed?.reply || "").trim() || "I am ready. Please continue.";
  const intent = String(parsed?.intent || "GENERAL").trim().toUpperCase().replace(/[^A-Z0-9_]/g, "_").slice(0, 60) || "GENERAL";
  const shouldContinue = parsed?.shouldContinue !== false;
  const supported = new Set([
    "CREATE_SITE", "UPDATE_SITE", "CREATE_NOTICE", "UPDATE_NOTICE",
    "COMPLETE_NOTICE", "CREATE_MATERIAL", "UPDATE_MATERIAL", "SAVE_MEMORY"
  ]);
  const actions = Array.isArray(parsed?.actions)
    ? parsed.actions
        .map(action => ({
          type: String(action?.type || "").trim().toUpperCase(),
          payload: action?.payload && typeof action.payload === "object" && !Array.isArray(action.payload)
            ? action.payload
            : {}
        }))
        .filter(action => supported.has(action.type))
        .slice(0, 8)
    : [];

  return { reply, intent, shouldContinue, actions };
}

function extractOutputText(payload) {
  if (typeof payload?.output_text === "string" && payload.output_text.trim()) return payload.output_text.trim();
  if (!Array.isArray(payload?.output)) return "";
  const chunks = [];
  for (const item of payload.output) {
    if (!Array.isArray(item?.content)) continue;
    for (const content of item.content) {
      if (content?.type === "output_text" && typeof content.text === "string") chunks.push(content.text);
    }
  }
  return chunks.join("").trim();
}

async function readJsonOrText(response) {
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) return response.json();
  return response.text();
}

function openAiError(status, payload) {
  const message = typeof payload === "object" && payload !== null
    ? payload?.error?.message || payload?.message || JSON.stringify(payload)
    : String(payload || "OpenAI request failed");
  const error = new Error(message);
  error.status = status;
  return error;
}

function requireApiKey() {
  if (!apiKey || apiKey === "sk-your-key-here") {
    const error = new Error("OPENAI_API_KEY is not configured in server/.env");
    error.status = 503;
    throw error;
  }
}

function sendError(res, error) {
  const status = Number(error?.status || 500);
  const safeStatus = status >= 400 && status <= 599 ? status : 500;
  console.error(error);
  res.status(safeStatus).json({ error: String(error?.message || "Unexpected server error") });
}
