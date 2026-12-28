import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { createClient } from "@supabase/supabase-js";
import { GoogleGenAI } from "@google/genai";
import dns from "dns/promises";
import QRCode from "qrcode";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const port = process.env.PORT || 3000;

const apiKey = process.env.GEMINI_API_KEY;
const sitePassword = process.env.SITE_PASSWORD;
const supabaseUrl = process.env.SUPABASE_URL;
const supabaseAnonKey = process.env.SUPABASE_ANON_KEY;
const supabaseServiceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;

if (!apiKey) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  process.exit(1);
}
if (!supabaseUrl || !supabaseAnonKey) {
  console.error("Missing SUPABASE_URL or SUPABASE_ANON_KEY environment variable.");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey });
const supabaseAdmin = supabaseServiceKey
  ? createClient(supabaseUrl, supabaseServiceKey, {
      auth: { autoRefreshToken: false, persistSession: false },
    })
  : null;
const supabaseAnon = createClient(supabaseUrl, supabaseAnonKey, {
  auth: { autoRefreshToken: false, persistSession: false },
});

function getBaseUrl(req) {
  const proto = String(req.headers["x-forwarded-proto"] || req.protocol || "https").split(",")[0].trim();
  return `${proto}://${req.get("host")}`;
}

function extractTelHref(contact) {
  const m = String(contact || "").match(/\+?\d[\d\s\-()]{6,}\d/);
  return m ? m[0].replace(/[\s\-()]/g, "") : "";
}
const MODEL_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"];

async function generateWithFallback(contents, config = undefined) {
  let lastErr;
  for (const model of MODEL_CHAIN) {
    try {
      const params = { model, contents };
      if (config) params.config = config;
      return await ai.models.generateContent(params);
    } catch (err) {
      lastErr = err;
      console.error(`Model ${model} failed:`, err?.message || err);
    }
  }
  throw lastErr;
}

app.use((req, res, next) => {
  res.setHeader("Strict-Transport-Security", "max-age=31536000; includeSubDomains");
  next();
});
app.use((req, res, next) => {
  if (req.headers["x-forwarded-proto"] === "http") {
    return res.redirect(301, `https://${req.headers.host}${req.url}`);
  }
  next();
});
app.use(express.json({ limit: "15mb" }));

// ---- Security: Supabase JWT Auth & Rate Limiting ----
const rateLimitMap = new Map();
const RATE_LIMIT_WINDOW_MS = 60 * 1000; // 1 minute
const MAX_REQUESTS_PER_WINDOW = 15;     // Max 15 AI calls per user/IP per minute

function apiRateLimiter(req, res, next) {
  const key = req.user?.id || req.ip || "anonymous";
  const now = Date.now();
  const record = rateLimitMap.get(key) || { count: 0, startTime: now };

  if (now - record.startTime > RATE_LIMIT_WINDOW_MS) {
    record.count = 1;
    record.startTime = now;
  } else {
    record.count += 1;
  }

  rateLimitMap.set(key, record);

  if (record.count > MAX_REQUESTS_PER_WINDOW) {
    return res.status(429).json({
      error: "Too many requests. Please wait a minute and try again.",
    });
  }
  next();
}

async function requireSupabaseAuth(req, res, next) {
  try {
    const authHeader = req.headers.authorization || "";
    const token = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : null;

    if (!token) {
      return res.status(401).json({ error: "Authentication required. Please log in." });
    }

    // Verify token directly against your Supabase project
    const supabaseUrl = process.env.SUPABASE_URL;
    const supabaseAnonKey = process.env.SUPABASE_ANON_KEY;
    if (!supabaseUrl || !supabaseAnonKey) {
      return res.status(500).json({ error: "Server missing Supabase configuration." });
    }

    const userRes = await fetch(`${supabaseUrl}/auth/v1/user`, {
      headers: {
        Authorization: `Bearer ${token}`,
        apikey: supabaseAnonKey,
      },
    });

    if (!userRes.ok) {
      return res.status(401).json({ error: "Session expired or invalid. Please log in again." });
    }

    const userData = await userRes.json();
    req.user = userData;
    next();
  } catch (err) {
    console.error("Auth check error:", err);
    return res.status(500).json({ error: "Authentication check failed." });
  }
}

function safeParseJsonObject(text) {
  const cleaned = String(text || "")
    .trim()
    .replace(/^```json\s*/i, "")
    .replace(/^```\s*/i, "")
    .replace(/```$/i, "")
    .trim();

  try {
    return JSON.parse(cleaned);
  } catch {
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start !== -1 && end !== -1 && end > start) {
      return JSON.parse(cleaned.slice(start, end + 1));
    }
    throw new Error("Model did not return valid JSON.");
  }
}

// ---- Shared Formatting & Patient Profile Helpers ----
function escServerHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function calcBmi(heightCm, weightKg) {
  const h = parseFloat(heightCm);
  const w = parseFloat(weightKg);
  if (!Number.isFinite(h) || h <= 0 || !Number.isFinite(w) || w <= 0) return null;
  return (w / ((h / 100) * (h / 100))).toFixed(1);
}

// Note: Intentionally excludes emergencyContact so personal phone details are never sent to AI prompts
function formatPatientForPrompt(p = {}) {
  const safeP = p || {};
  const height = safeP.heightCm || safeP.height_cm || "";
  const weight = safeP.weightKg || safeP.weight_kg || "";
  const bloodGroup = safeP.bloodGroup || safeP.blood_group || "";
  const bmi = calcBmi(height, weight);

  const lines = [
    `Name: ${safeP.patientName || safeP.patient_name || "Not provided"}`,
    `Age/DOB: ${safeP.ageOrDob || safeP.age_or_dob || "Not provided"}`,
    `Primary Specialist: ${safeP.doctorName || safeP.doctor_name || "Not provided"}`,
    `Known Allergies: ${safeP.allergies || "Not specified"}`,
  ];
  if (safeP.sex) lines.push(`Sex: ${safeP.sex}`);
  if (height) lines.push(`Height: ${height} cm`);
  if (weight) lines.push(`Weight: ${weight} kg`);
  if (bmi) lines.push(`BMI: ${bmi} kg/m²`);
  if (bloodGroup) lines.push(`Blood Group: ${bloodGroup}`);
  return lines.join("\n");
  const conditions = safeP.conditions || "";
  const isPregnant = Boolean(safeP.isPregnant ?? safeP.is_pregnant);
  const isBreastfeeding = Boolean(safeP.isBreastfeeding ?? safeP.is_breastfeeding);
  if (conditions) lines.push(`Medical Conditions: ${conditions}`);
  if (isPregnant) lines.push("Status: PREGNANT — check pregnancy safety carefully");
  if (isBreastfeeding) lines.push("Status: BREASTFEEDING — check lactation safety carefully");
}

// Public read-only Doctor Share Link route
app.get("/doctor/:token", async (req, res) => {
  const { token } = req.params;
  const uuidRegex = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  if (!uuidRegex.test(token)) {
    return res.status(400).send("<h2>Invalid share link</h2>");
  }
  if (!supabaseAdmin) {
    return res.status(503).send("<h2>Doctor share view is not configured on the server yet.</h2>");
  }

  try {
    const { data: link, error: linkErr } = await supabaseAdmin
      .from("share_links")
      .select("token, user_id, label, expires_at, is_active")
      .eq("token", token)
      .maybeSingle();

    if (linkErr || !link || !link.is_active) {
      return res.status(404).send("<h2>This doctor share link is invalid or has been revoked.</h2>");
    }
    if (new Date(link.expires_at).getTime() <= Date.now()) {
      return res.status(410).send("<h2>This doctor share link has expired.</h2>");
    }

    const uid = link.user_id;
    const [profileRes, medsRes, labsRes, eventsRes] = await Promise.all([
      supabaseAdmin.from("profiles").select("*").eq("id", uid).maybeSingle(),
      supabaseAdmin.from("medications").select("*").eq("user_id", uid).order("start_date", { ascending: false }),
      supabaseAdmin.from("lab_results").select("*").eq("user_id", uid).order("report_date", { ascending: false }),
      supabaseAdmin.from("health_events").select("*").eq("user_id", uid).order("event_date", { ascending: false }),
    ]);

    const p = profileRes.data || {};
    const meds = medsRes.data || [];
    const labs = labsRes.data || [];
    const events = eventsRes.data || [];

    const esc = escServerHtml;

    const bmi = calcBmi(p.height_cm, p.weight_kg);
    const extraItems = [
      p.sex ? `<div><strong>Sex:</strong> ${esc(p.sex)}</div>` : "",
      p.height_cm ? `<div><strong>Height:</strong> ${esc(p.height_cm)} cm</div>` : "",
      p.weight_kg ? `<div><strong>Weight:</strong> ${esc(p.weight_kg)} kg</div>` : "",
      bmi ? `<div><strong>BMI:</strong> ${esc(bmi)} kg/m²</div>` : "",
      p.blood_group ? `<div><strong>Blood Group:</strong> ${esc(p.blood_group)}</div>` : "",
      p.conditions ? `<div><strong>Conditions:</strong> ${esc(p.conditions)}</div>` : "",
      p.is_pregnant ? `<div style="color:#b91c1c;"><strong>Status:</strong> Pregnant</div>` : "",
      p.is_breastfeeding ? `<div style="color:#0369a1;"><strong>Status:</strong> Breastfeeding</div>` : "",
      p.emergency_contact ? `<div><strong>Emergency Contact:</strong> ${esc(p.emergency_contact)}</div>` : "",
    ].filter(Boolean);

    const extraProfileHtml = extraItems.length
      ? `<div style="display:flex;flex-wrap:wrap;gap:10px 20px;margin-top:10px;padding-top:10px;border-top:1px solid #e2e8f0;font-size:0.88rem;color:#334155;">${extraItems.join("")}</div>`
      : "";

    const medRows = meds.length
      ? meds
          .map(
            (m) =>
              `<tr><td><strong>${esc(m.name)}</strong></td><td>${esc(m.dose || "-")}</td><td>${esc(m.freq || "-")}</td><td>${esc(m.type || "-")}</td><td>${esc(m.start_date || "-")}</td></tr>`
          )
          .join("")
      : `<tr><td colspan="5">No medications recorded.</td></tr>`;

    const labRows = labs.length
      ? labs
          .map(
            (l) =>
              `<tr><td><strong>${esc(l.test)}</strong></td><td>${esc(l.value)}</td><td>${esc(l.unit || "-")}</td><td><strong>${esc(l.flag || "-")}</strong></td><td>${esc(l.report_date || "-")}</td></tr>`
          )
          .join("")
      : `<tr><td colspan="5">No lab results recorded.</td></tr>`;

    const eventRows = events.length
      ? events
          .map(
            (ev) =>
              `<tr><td>${esc(ev.event_type)}</td><td><strong>${esc(ev.name)}</strong></td><td>${esc(ev.event_date || "-")}</td><td>${esc(ev.severity)}</td><td>${esc(ev.notes || "-")}</td></tr>`
          )
          .join("")
      : `<tr><td colspan="5">No symptoms or new diseases logged.</td></tr>`;

    res.send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MEDIQEN — Read-Only GP Summary</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #f4f7fb; color: #0f172a; margin: 0; padding: 24px; }
    .wrap { max-width: 920px; margin: 0 auto; display: grid; gap: 16px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; }
    h1 { margin: 0 0 4px; color: #0f766e; font-size: 1.4rem; }
    h2 { margin: 0 0 10px; font-size: 1.05rem; color: #115e59; }
    .meta { color: #475569; font-size: 0.9rem; }
    .alert { background: #fffbeb; border: 1px solid #fde68a; color: #78350f; padding: 10px 14px; border-radius: 8px; font-size: 0.88rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; }
    th { color: #475569; font-size: 0.8rem; }
    button { background: #0f766e; color: #fff; border: none; border-radius: 8px; padding: 9px 14px; font-weight: 600; cursor: pointer; }
    @media print { button { display: none; } body { background: #fff; padding: 0; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
      <div>
        <h1>MEDIQEN — Read-Only GP Summary</h1>
        <div class="meta">${esc(link.label || "GP Visit Summary")} • Valid until ${esc(new Date(link.expires_at).toLocaleString())}</div>
      </div>
      <button onclick="window.print()">Print / Save PDF</button>
    </div>

    <div class="alert">
      <strong>Read-Only Clinical Context:</strong> Review onset dates of symptoms/conditions against chronic medication start dates and lab flags to avoid prescribing cascades.
    </div>

    <div class="card">
      <h2>Patient Profile</h2>
      <p><strong>Name:</strong> ${esc(p.patient_name || "-")} &nbsp;|&nbsp; <strong>Age/DOB:</strong> ${esc(p.age_or_dob || "-")} &nbsp;|&nbsp; <strong>Specialist:</strong> ${esc(p.doctor_name || "-")}</p>
      <p><strong>Known Allergies:</strong> ${esc(p.allergies || "None reported")}</p>
      <p><strong>History Notes:</strong> ${esc(p.history_notes || "None")}</p>
      ${extraProfileHtml}
    </div>

    <div class="card">
      <h2>Current Medications, Vitamins & Supplements</h2>
      <table><thead><tr><th>Name</th><th>Dose</th><th>Frequency</th><th>Type</th><th>Started</th></tr></thead><tbody>${medRows}</tbody></table>
    </div>

    <div class="card">
      <h2>Recent Lab Results</h2>
      <table><thead><tr><th>Test</th><th>Value</th><th>Unit</th><th>Flag</th><th>Date</th></tr></thead><tbody>${labRows}</tbody></table>
    </div>

    <div class="card">
      <h2>Symptom & New Disease Timeline</h2>
      <table><thead><tr><th>Category</th><th>Condition / Symptom</th><th>Started</th><th>Severity</th><th>Notes</th></tr></thead><tbody>${eventRows}</tbody></table>
    </div>
  </div>
</body>
</html>`);
  } catch (err) {
    console.error("Doctor share view error:", err);
    res.status(500).send("<h2>Unable to load doctor summary.</h2>");
  }
});

if (sitePassword) {
  app.use((req, res, next) => {
    const authHeader = req.headers.authorization || "";
    if (!authHeader.startsWith("Basic ")) {
      res.setHeader("WWW-Authenticate", 'Basic realm="MEDIQEN Platform"');
      return res.status(401).send("Authentication required");
    }
    const decoded = Buffer.from(authHeader.slice(6), "base64").toString("utf8");
    const [, password] = decoded.split(":");
    if (password !== sitePassword) {
      res.setHeader("WWW-Authenticate", 'Basic realm="MEDIQEN Platform"');
      return res.status(401).send("Invalid credentials");
    }
    next();
  });
}

app.use(express.static(path.join(__dirname, "public")));

app.get("/api/config", (req, res) => {
  res.json({
    supabaseUrl,
    supabaseAnonKey,
    doctorShareEnabled: Boolean(supabaseAdmin),
  });
});

// 1. Extract Prescription (strict JSON + model fallback + clear errors)
app.post("/api/extract-prescription", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { base64Data, mimeType } = req.body || {};
    if (!base64Data) {
      return res.status(400).json({ error: "Please upload a prescription image or PDF." });
    }
    const resolvedMime = mimeType || "application/pdf";

    const prompt = `
Extract patient and prescription details from this document.
Return ONLY valid JSON with this exact structure:
{
  "patientName": "",
  "ageOrDob": "",
  "doctorName": "",
  "prescriptionDate": "",
  "allergies": "",
  "diagnosisOrNotes": "",
  "medications": [
    { "name": "", "dose": "", "freq": "", "type": "Prescription", "start": "" }
  ]
}
Use YYYY-MM-DD for dates if visible, otherwise "". If a field is unreadable or missing, use "".
`;

    const response = await generateWithFallback(
      [{ inlineData: { data: base64Data, mimeType: resolvedMime } }, prompt],
      { responseMimeType: "application/json" }
    );

    const parsed = safeParseJsonObject(response.text);
    const rawMeds = Array.isArray(parsed.medications)
      ? parsed.medications
      : Array.isArray(parsed.medicines)
      ? parsed.medicines
      : [];

    const normalized = {
      patientName: String(parsed.patientName || parsed.patient_name || "").trim(),
      ageOrDob: String(parsed.ageOrDob || parsed.age || "").trim(),
      doctorName: String(parsed.doctorName || parsed.doctor_name || "").trim(),
      prescriptionDate: String(parsed.prescriptionDate || parsed.date || "").trim(),
      allergies: String(parsed.allergies || "").trim(),
      diagnosisOrNotes: String(parsed.diagnosisOrNotes || parsed.notes || "").trim(),
      medications: rawMeds
        .map((m) => ({
          name: String(m?.name || m?.medicine || m?.drug || "").trim(),
          dose: String(m?.dose || m?.dosage || "").trim(),
          freq: String(m?.freq || m?.frequency || "").trim(),
          type: String(m?.type || "Prescription").trim(),
          start: String(m?.start || m?.start_date || "").trim(),
        }))
        .filter((m) => m.name),
    };

    res.json({ extracted: normalized });
  } catch (err) {
    console.error("Prescription extract error:", err);
    res.status(500).json({
      error: `Prescription read error: ${err?.message || "Unknown server error"}`,
    });
  }
});

// 2. Extract Lab Report (strict JSON + model fallback + clear errors)
app.post("/api/extract-lab", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { base64Data, mimeType } = req.body || {};
    if (!base64Data) {
      return res.status(400).json({ error: "Please upload a lab report image or PDF." });
    }
    const resolvedMime = mimeType || "application/pdf";

    const prompt = `
Extract key lab test results from this medical lab report.
Return ONLY valid JSON with this exact structure:
{
  "reportDate": "",
  "labName": "",
  "results": [
    { "test": "", "value": "", "unit": "", "flag": "" }
  ]
}
Use YYYY-MM-DD for reportDate if visible, otherwise "".
For "flag", use "High", "Low", "Normal", or "" if not shown on the report.
`;

    const response = await generateWithFallback(
      [{ inlineData: { data: base64Data, mimeType: resolvedMime } }, prompt],
      { responseMimeType: "application/json" }
    );

    const parsed = safeParseJsonObject(response.text);
    const rawResults = Array.isArray(parsed.results) ? parsed.results : [];

    const normalized = {
      reportDate: String(parsed.reportDate || parsed.date || "").trim(),
      labName: String(parsed.labName || "").trim(),
      results: rawResults
        .map((r) => ({
          test: String(r?.test || r?.name || "").trim(),
          value: String(r?.value ?? "").trim(),
          unit: String(r?.unit || "").trim(),
          flag: String(r?.flag || "").trim(),
        }))
        .filter((r) => r.test),
    };

    res.json({ extracted: normalized });
  } catch (err) {
    console.error("Lab extract error:", err);
    res.status(500).json({
      error: `Lab read error: ${err?.message || "Unknown server error"}`,
    });
  }
});

// 3. Chronic-Care & GP Doctor Safety Analysis
app.post("/api/analyze", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { patient, meds, events, labs, newItem, historyNotes } = req.body || {};

    if ((!meds || meds.length === 0) && (!events || events.length === 0) && !newItem) {
      return res.status(400).json({ error: "Please add at least one medication, symptom/disease event, or new medicine." });
    }

    const prompt = `
You are a clinical medication-safety support assistant designed specifically for patients on chronic medications visiting a general practitioner (GP) who does not know their full specialist history.

Patient Profile:
${formatPatientForPrompt(patient)}

Current Chronic Medications & Supplements: ${JSON.stringify(meds || [], null, 2)}
Symptom / New Disease Timeline (with onset dates): ${JSON.stringify(events || [], null, 2)}
Lab Results (with dates/flags): ${JSON.stringify(labs || [], null, 2)}
New Medicine Being Considered by GP: ${newItem || "None"}
Past History / Notes: ${historyNotes || "None"}

Respond clearly using these exact headings (short, scannable bullet points for a busy GP doctor):
1. **Risk Summary** (Low / Moderate / High / Urgent — 1 sentence reason)
2. **GP Quick-View: Could the New Symptom/Condition Be Medicine-Related?** (Check onset dates of symptoms/diseases vs. medication start dates and lab changes to spot possible prescribing cascades or side effects)
3. **Compatibility of New Medicine** (Check duplication, same-class overlap, drug–drug, drug–supplement, and renal/hepatic caution based on provided labs)
4. **Drug–Food & Lifestyle Interactions**
5. **Possible Future Complications to Monitor** (Based on chronic medication history & lab trends)
6. **Questions for the Doctor Before Adding Another Pill** (e.g., whether an existing dose can be adjusted or switched instead of adding a new drug)

Include a brief disclaimer that this is educational decision support only and never to stop or change a prescription without a qualified doctor or pharmacist. Do not invent reference ranges not present in the data.
`;

    const response = await generateWithFallback(prompt);

    res.json({ result: response.text || "No response generated." });
  } catch (err) {
    console.error("Gemini error:", err);
    res.status(500).json({ error: `Safety analysis error: ${err?.message || "Check server logs."}` });
  }
});

// 4. Simple Malayalam / Arabic Family Summary for Elderly Parents
app.post("/api/translate-summary", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { reportText, language } = req.body || {};
    if (!reportText || !String(reportText).trim()) {
      return res.status(400).json({ error: "Please run Safety Check first to generate the English report." });
    }
    if (language !== "ml" && language !== "ar") {
      return res.status(400).json({ error: "Unsupported language. Use 'ml' or 'ar'." });
    }

    const prompt =
      language === "ml"
        ? `
You are translating a clinical medication-safety report into VERY SIMPLE, warm, everyday Malayalam (മലയാളം script) so elderly parents can easily understand it.

Rules:
- Avoid difficult Sanskritized or heavy medical jargon; use simple spoken Malayalam.
- Keep exact medicine brand names (in English letters where clearer), doses (e.g., 500 mg), and lab numbers unchanged.
- Do not invent facts or change any warning level.
- Use short, easy-to-read bullet points with these 4 exact headings:
  1. ചുരുക്കത്തിൽ (Summary)
  2. പ്രധാന മുന്നറിയിപ്പുകൾ (Important Warnings)
  3. ഡോക്ടറോട് ചോദിക്കേണ്ടവ (Questions for the Doctor)
  4. ശ്രദ്ധിക്കുക (Reminder: never stop or change any prescribed medicine without asking a doctor or pharmacist)

English Report:
${String(reportText).slice(0, 12000)}
`
        : `
You are translating a clinical medication-safety report into SIMPLE, clear Modern Standard Arabic (العربية) so elderly parents and family members can easily understand it.

Rules:
- Use calm, easy everyday Arabic phrasing rather than overly technical terms.
- Keep exact medicine brand names (keep English brand names in brackets where helpful), doses (e.g., 500 mg), and lab numbers unchanged.
- Do not invent facts or change any warning level.
- Use short, easy-to-read bullet points with these 4 exact headings:
  1. الملخص السريع
  2. أهم التنبيهات والتعارضات
  3. أسئلة مهمة للطبيب
  4. تنبيه مهم (Do not stop or change any prescribed medicine without asking a doctor or pharmacist)

English Report:
${String(reportText).slice(0, 12000)}
`;

    const response = await generateWithFallback(prompt);
    res.json({
      summary: response.text || "Unable to generate summary.",
      language,
    });
  } catch (err) {
    console.error("Translate summary error:", err);
    res.status(500).json({
      error: `Summary translation error: ${err?.message || "Check server logs."}`,
    });
  }
});

// 5. Scan Medicine Box / Vitamin Bottle Label (Front + optional Back ingredients photo)
app.post("/api/scan-medicine-box", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { images, base64Data, mimeType } = req.body || {};
    const rawList = Array.isArray(images) && images.length
      ? images
      : base64Data
      ? [{ base64Data, mimeType }]
      : [];

    const validImages = rawList
      .filter((img) => img && img.base64Data)
      .slice(0, 2)
      .map((img) => ({
        inlineData: {
          data: String(img.base64Data),
          mimeType: String(img.mimeType || "image/jpeg"),
        },
      }));

    if (!validImages.length) {
      return res.status(400).json({ error: "Please select at least one clear photo of the medicine box or vitamin bottle." });
    }

    const prompt = `
You are reading photo(s) of a medicine box, blister strip, or vitamin/dietary supplement bottle (front and/or back label).
Extract ONLY what is clearly visible on the label. Do NOT guess or invent ingredients, strengths, or dosing instructions.
Return ONLY valid JSON with this exact structure:
{
  "name": "",
  "activeIngredients": "",
  "dose": "",
  "suggestedFreq": "",
  "type": "OTC",
  "manufacturer": "",
  "labelWarnings": "",
  "confidence": "High"
}
Rules:
- "name": Exact brand/product name (e.g., "Panadol Extra", "Sunshine Nutrition Vitamin D3"). If unreadable or not a medicine/supplement, return "".
- "activeIngredients": Concise comma-separated active ingredients with strength if printed (e.g., "Paracetamol 500 mg, Caffeine 65 mg" or "Cholecalciferol (Vitamin D3) 5000 IU, Vitamin K2 100 mcg"). For a long multivitamin list, summarize the top key actives plus "Multivitamin & Minerals".
- "dose": Strength per tablet/capsule/serving if visible (e.g., "500 mg", "1000 IU / softgel", "5 ml").
- "suggestedFreq": Fill ONLY if explicitly printed on the box/label (e.g., "1 tablet daily with food"), otherwise "".
- "type": Must be strictly one of "Prescription", "OTC", "Vitamin", or "Supplement/Herbal".
- "labelWarnings": Short summary of any key printed caution (e.g., "Contains paracetamol", "Do not exceed 4 doses in 24h"), or "".
- "confidence": "High", "Medium", or "Low".
`;

    const response = await generateWithFallback(
      [...validImages, prompt],
      { responseMimeType: "application/json" }
    );

    const parsed = safeParseJsonObject(response.text);
    const allowedTypes = new Set(["Prescription", "OTC", "Vitamin", "Supplement/Herbal"]);
    const rawType = String(parsed.type || "").trim();
    const allowedConf = new Set(["High", "Medium", "Low"]);
    const rawConf = String(parsed.confidence || "Medium").trim();

    const normalized = {
      name: String(parsed.name || parsed.brandName || "").trim(),
      activeIngredients: String(parsed.activeIngredients || parsed.ingredients || "").trim(),
      dose: String(parsed.dose || parsed.strength || "").trim(),
      suggestedFreq: String(parsed.suggestedFreq || parsed.frequency || "").trim(),
      type: allowedTypes.has(rawType) ? rawType : "OTC",
      manufacturer: String(parsed.manufacturer || "").trim(),
      labelWarnings: String(parsed.labelWarnings || parsed.warnings || "").trim(),
      confidence: allowedConf.has(rawConf) ? rawConf : "Medium",
    };

    if (!normalized.name && !normalized.activeIngredients) {
      return res.status(422).json({
        error: "Could not clearly read a medicine or supplement label. Try a brighter, closer photo of both front and ingredients side.",
      });
    }

    res.json({ extracted: normalized });
  } catch (err) {
    console.error("Medicine box scan error:", err);
    res.status(500).json({
      error: `Label scan error: ${err?.message || "Unknown server error"}`,
    });
  }
});

// 6. Personalized Chronic-Care Monitoring, Lifestyle & Nutrient Discussion Guide
app.post("/api/care-plan", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  try {
    const { patient, meds, labs, events, historyNotes, language } = req.body || {};
    const activeMeds = Array.isArray(meds)
      ? meds.filter((m) => (m?.status || "Active") !== "Stopped")
      : [];

    if (
      !activeMeds.length &&
      (!Array.isArray(labs) || !labs.length) &&
      (!Array.isArray(events) || !events.length) &&
      !String(historyNotes || "").trim()
    ) {
      return res.status(400).json({
        error: "Please add at least one active medication, lab result, symptom, or condition note first.",
      });
    }

    const lang = language === "ml" || language === "ar" ? language : "en";
    const langInstruction =
      lang === "ml"
        ? `Write all descriptive text in VERY SIMPLE, warm everyday Malayalam (മലയാളം script) easy for elderly parents. Keep exact medicine brand names, test names (like HbA1c, eGFR, Vitamin B12), and numbers in English letters where clearer.`
        : lang === "ar"
        ? `Write all descriptive text in SIMPLE, clear Modern Standard Arabic (العربية). Keep exact medicine brand names, test names (like HbA1c, eGFR, Vitamin B12), and numbers in English letters where clearer.`
        : `Write in clear, concise plain English suitable for both a patient and a GP.`;

    const prompt = `
You are a cautious clinical decision-support educator helping a patient on chronic medications prepare safe follow-up care and lifestyle habits.

${langInstruction}

Patient Profile (check allergies carefully):
${formatPatientForPrompt(patient)}

Active Medications & Supplements: ${JSON.stringify(activeMeds, null, 2)}
Lab Results (flags/dates): ${JSON.stringify(labs || [], null, 2)}
Symptoms / New Conditions: ${JSON.stringify(events || [], null, 2)}
Conditions / History Notes: ${historyNotes || "None"}

Strict safety rules:
- NEVER diagnose or tell the patient to start, stop, or change a prescription dose on their own.
- NEVER prescribe exact supplement doses (e.g., do NOT say "take 5000 IU daily"). Frame vitamins/supplements strictly as items to **discuss testing or reviewing with a doctor/pharmacist**.
- Check current allergies, flagged labs, and active blood thinners/BP/kidney meds before mentioning any nutrient or supplement (for example: do NOT suggest Vitamin K2 with warfarin, do NOT suggest potassium supplements with ARBs/ACEi/spironolactone or High Potassium, do NOT suggest extra Vitamin D if Vitamin D lab is High, do NOT suggest iron unless anemia/low ferritin is confirmed).
- Tailor lifestyle suggestions practically to everyday South Asian / Middle Eastern routines when helpful (walking, balanced meals, hydration, sleep, sick-day caution).

Return ONLY valid JSON with this exact structure:
{
  "summary": "",
  "bloodTests": [
    { "name": "", "why": "", "whenToAsk": "" }
  ],
  "watchSymptoms": [
    { "symptom": "", "reason": "", "urgency": "Routine" }
  ],
  "lifestyleChanges": [
    { "title": "", "tip": "" }
  ],
  "supplementsToDiscuss": [
    { "item": "", "reason": "", "caution": "" }
  ],
  "safetyRules": [""],
  "disclaimer": ""
}
Keep each list concise (3 to 6 high-relevance items per list, max 5 safetyRules).
For "urgency" use ONLY "Routine", "Prompt", or "Urgent".
`;

    const response = await generateWithFallback(prompt, {
      responseMimeType: "application/json",
    });

    const parsed = safeParseJsonObject(response.text);
    const arr = (x) => (Array.isArray(x) ? x : []);
    const allowedUrgency = new Set(["Routine", "Prompt", "Urgent"]);

    const normalized = {
      language: lang,
      summary: String(parsed.summary || "").trim(),
      bloodTests: arr(parsed.bloodTests)
        .map((t) => ({
          name: String(t?.name || "").trim(),
          why: String(t?.why || "").trim(),
          whenToAsk: String(t?.whenToAsk || "").trim(),
        }))
        .filter((t) => t.name)
        .slice(0, 8),
      watchSymptoms: arr(parsed.watchSymptoms)
        .map((s) => {
          const u = String(s?.urgency || "Routine").trim();
          return {
            symptom: String(s?.symptom || "").trim(),
            reason: String(s?.reason || "").trim(),
            urgency: allowedUrgency.has(u) ? u : "Routine",
          };
        })
        .filter((s) => s.symptom)
        .slice(0, 8),
      lifestyleChanges: arr(parsed.lifestyleChanges)
        .map((l) => ({
          title: String(l?.title || "").trim(),
          tip: String(l?.tip || "").trim(),
        }))
        .filter((l) => l.title || l.tip)
        .slice(0, 8),
      supplementsToDiscuss: arr(parsed.supplementsToDiscuss)
        .map((v) => ({
          item: String(v?.item || "").trim(),
          reason: String(v?.reason || "").trim(),
          caution: String(v?.caution || "").trim(),
        }))
        .filter((v) => v.item)
        .slice(0, 6),
      safetyRules: arr(parsed.safetyRules)
        .map((r) => String(r || "").trim())
        .filter(Boolean)
        .slice(0, 6),
      disclaimer:
        String(parsed.disclaimer || "").trim() ||
        "Educational decision support only. Do not start any supplement or stop/change prescribed medicines without checking with your doctor or pharmacist.",
    };

    res.json({ plan: normalized });
  } catch (err) {
    console.error("Care plan error:", err);
    res.status(500).json({
      error: `Care guide error: ${err?.message || "Check server logs."}`,
    });
  }
});

// Free RxNorm Drug Search API (No API key required)
app.get("/api/drug-search", async (req, res) => {
  const q = String(req.query.q || "").trim();
  if (q.length < 3) return res.json({ results: [] });

  try {
    const url = `[https://rxnav.nlm.nih.gov/REST/drugs.json?name=$](https://rxnav.nlm.nih.gov/REST/drugs.json?name=$){encodeURIComponent(q)}`;
    const response = await fetch(url);
    if (!response.ok) return res.json({ results: [] });

    const data = await response.json();
    const groups = data?.drugGroup?.conceptGroup || [];
    const results = [];
    const seen = new Set();

    for (const g of groups) {
      for (const item of g.conceptProperties || []) {
        const name = item.name;
        if (!name || seen.has(name.toLowerCase())) continue;
        seen.add(name.toLowerCase());
        results.push({
          brand: name,
          salt: item.synonym || "Active Ingredient (RxNorm)",
          type: "Prescription",
          category: "RxNorm Global DB",
          source: "api",
        });
        if (results.length >= 10) break;
      }
      if (results.length >= 10) break;
    }

    res.json({ results });
  } catch (err) {
    console.error("RxNorm search error:", err.message);
    res.json({ results: [] });
  }
});

app.get("/api/check-email", async (req, res) => {
  const email = String(req.query.email || "").trim().toLowerCase();
  const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
  if (!emailRegex.test(email)) {
    return res.json({ valid: false, reason: "Invalid email format. Please enter a valid email (e.g., name@gmail.com)." });
  }

  const domain = email.split("@")[1];
  try {
    const records = await dns.resolveMx(domain);
    if (!records || records.length === 0) {
      return res.json({ valid: false, reason: "This email domain cannot receive emails." });
    }
    res.json({ valid: true });
  } catch {
    res.json({ valid: false, reason: `The domain "@${domain}" does not exist. Please check for typos.` });
  }
});
// --- 1. Supabase UAE Medicine Catalog Search ---
app.get("/api/catalog-search", async (req, res) => {
  const raw = String(req.query.q || "").trim();
  // Strip PostgREST special filter chars before .or()
  const clean = raw.replace(/[%_(),.*\\]/g, " ").trim();
  if (clean.length < 2) return res.json({ results: [] });

  try {
    const { data, error } = await supabaseAnon
      .from("medicines_catalog")
      .select("brand, salt, type, category")
      .or(`brand.ilike.%${clean}%,salt.ilike.%${clean}%`)
      .limit(15);

    if (error) {
      console.error("Catalog search error:", error.message);
      return res.json({ results: [] });
    }
    res.json({ results: data || [] });
  } catch (err) {
    console.error("Catalog search exception:", err.message);
    res.json({ results: [] });
  }
});

// --- 2. Permanent Account Delete ---
app.delete("/api/account", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  if (!supabaseAdmin) {
    return res.status(503).json({ error: "Account deletion is not configured on the server yet." });
  }
  if (req.body?.confirm !== "DELETE") {
    return res.status(400).json({ error: "Please confirm account deletion by typing DELETE." });
  }

  const uid = req.user.id;
  try {
    // Delete child records explicitly first (avoids FK errors even if older tables lacked CASCADE)
    const userTables = [
      ["emergency_cards", "user_id"],
      ["share_links", "user_id"],
      ["health_events", "user_id"],
      ["lab_results", "user_id"],
      ["medications", "user_id"],
      ["profiles", "id"],
    ];
    for (const [table, col] of userTables) {
      const { error } = await supabaseAdmin.from(table).delete().eq(col, uid);
      if (error) {
        console.error(`Delete failed on ${table}:`, error.message);
        return res.status(500).json({ error: `Could not remove data from ${table}. Please try again.` });
      }
    }

    const { error: delErr } = await supabaseAdmin.auth.admin.deleteUser(uid);
    if (delErr) {
      console.error("Auth deleteUser error:", delErr.message);
      return res.status(500).json({ error: `Could not delete account: ${delErr.message}` });
    }

    res.json({ deleted: true });
  } catch (err) {
    console.error("Account delete error:", err);
    res.status(500).json({ error: "Account deletion failed. Please try again." });
  }
});

// --- 3. Emergency QR Card Management (Auth required) ---
async function buildQrPayload(req, card) {
  if (!card || !card.is_active) return null;
  const url = `${getBaseUrl(req)}/emergency/${card.token}`;
  const qrDataUrl = await QRCode.toDataURL(url, {
    width: 320,
    margin: 2,
    errorCorrectionLevel: "H",
    color: { dark: "#0f172a", light: "#ffffff" },
  });
  return { token: card.token, is_active: card.is_active, updated_at: card.updated_at, url, qrDataUrl };
}

app.get("/api/emergency-card", requireSupabaseAuth, async (req, res) => {
  if (!supabaseAdmin) return res.status(503).json({ error: "Emergency card requires SUPABASE_SERVICE_ROLE_KEY." });
  try {
    const { data: card, error } = await supabaseAdmin
      .from("emergency_cards")
      .select("token, is_active, updated_at")
      .eq("user_id", req.user.id)
      .maybeSingle();
    if (error) return res.status(500).json({ error: error.message });
    res.json({ card: await buildQrPayload(req, card) });
  } catch (err) {
    console.error("Emergency card fetch error:", err);
    res.status(500).json({ error: "Could not load emergency card." });
  }
});

app.post("/api/emergency-card", requireSupabaseAuth, apiRateLimiter, async (req, res) => {
  if (!supabaseAdmin) return res.status(503).json({ error: "Emergency card requires SUPABASE_SERVICE_ROLE_KEY." });
  try {
    const cryptoMod = await import("crypto");
    const newToken = cryptoMod.randomUUID();
    const { data: card, error } = await supabaseAdmin
      .from("emergency_cards")
      .upsert(
        {
          user_id: req.user.id,
          token: newToken,
          is_active: true,
          updated_at: new Date().toISOString(),
        },
        { onConflict: "user_id" }
      )
      .select("token, is_active, updated_at")
      .single();
    if (error) return res.status(500).json({ error: error.message });
    res.json({ card: await buildQrPayload(req, card) });
  } catch (err) {
    console.error("Emergency card create error:", err);
    res.status(500).json({ error: "Could not generate emergency QR card." });
  }
});

app.delete("/api/emergency-card", requireSupabaseAuth, async (req, res) => {
  if (!supabaseAdmin) return res.status(503).json({ error: "Emergency card requires SUPABASE_SERVICE_ROLE_KEY." });
  const { error } = await supabaseAdmin
    .from("emergency_cards")
    .update({ is_active: false, updated_at: new Date().toISOString() })
    .eq("user_id", req.user.id);
  if (error) return res.status(500).json({ error: error.message });
  res.json({ revoked: true });
});

// --- 4. Public Read-Only Emergency ER Card Page ---
app.get("/emergency/:token", async (req, res) => {
  res.setHeader("X-Robots-Tag", "noindex, nofollow");
  res.setHeader("Cache-Control", "no-store");

  const { token } = req.params;
  const uuidRegex = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  if (!uuidRegex.test(token)) return res.status(400).send("<h2>Invalid emergency card link</h2>");
  if (!supabaseAdmin) return res.status(503).send("<h2>Emergency card is not configured yet.</h2>");

  try {
    const { data: card, error } = await supabaseAdmin
      .from("emergency_cards")
      .select("user_id, is_active, updated_at")
      .eq("token", token)
      .maybeSingle();
    if (error || !card || !card.is_active) {
      return res.status(404).send("<h2>This emergency card has been revoked or does not exist.</h2>");
    }

    const [pRes, mRes] = await Promise.all([
      supabaseAdmin
        .from("profiles")
        .select("patient_name, age_or_dob, sex, blood_group, allergies, conditions, is_pregnant, emergency_contact, doctor_name")
        .eq("id", card.user_id)
        .maybeSingle(),
      supabaseAdmin
        .from("medications")
        .select("name, dose, freq, type, status")
        .eq("user_id", card.user_id)
        .order("name", { ascending: true }),
    ]);

    const p = pRes.data || {};
    const activeMeds = (mRes.data || []).filter((m) => (m.status || "Active") !== "Stopped");
    const tel = extractTelHref(p.emergency_contact);
    const esc = escServerHtml;

    const medsHtml = activeMeds.length
      ? activeMeds
          .map(
            (m) => `<li><strong>${esc(m.name)}</strong>${m.dose ? ` — ${esc(m.dose)}` : ""}${m.freq ? ` <span class="muted">(${esc(m.freq)})</span>` : ""}</li>`
          )
          .join("")
      : `<li class="muted">No active medicines listed.</li>`;

    res.send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="robots" content="noindex,nofollow" />
  <title>Emergency Medical Card</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #fef2f2; color: #0f172a; padding: 16px; }
    .card { max-width: 520px; margin: 0 auto; background: #fff; border: 2px solid #dc2626; border-radius: 16px; overflow: hidden; box-shadow: 0 10px 30px rgba(220,38,38,.14); }
    .top { background: #dc2626; color: #fff; padding: 16px 20px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    .top h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.02em; }
    .blood { background: #fff; color: #b91c1c; font-weight: 900; font-size: 1.1rem; padding: 6px 12px; border-radius: 999px; white-space: nowrap; }
    .body { padding: 18px 20px; display: grid; gap: 14px; }
    .block { border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; }
    .block:last-child { border-bottom: none; padding-bottom: 0; }
    .lbl { font-size: 0.72rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; margin-bottom: 4px; }
    .allergy { background: #fef2f2; border: 1.5px solid #dc2626; border-radius: 10px; padding: 10px 12px; color: #991b1b; font-weight: 800; font-size: 1rem; }
    .preg { display: inline-block; background: #fee2e2; color: #991b1b; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; margin-top: 6px; }
    ul { margin: 6px 0 0; padding-left: 18px; line-height: 1.6; }
    .muted { color: #64748b; font-weight: 400; }
    .call-btn { display: block; text-align: center; background: #15803d; color: #fff; text-decoration: none; padding: 12px; border-radius: 10px; font-weight: 800; margin-top: 8px; }
    .foot { font-size: 0.72rem; color: #64748b; text-align: center; padding: 10px 16px 14px; background: #f8fafc; }
  </style>
</head>
<body>
  <div class="card">
    <div class="top">
      <div>
        <h1>EMERGENCY MEDICAL CARD</h1>
        <div style="font-size:0.86rem;opacity:0.95;margin-top:2px;">${esc(p.patient_name || "Patient")}${p.age_or_dob ? ` • ${esc(p.age_or_dob)}` : ""}${p.sex ? ` • ${esc(p.sex)}` : ""}</div>
      </div>
      <div class="blood">${esc(p.blood_group || "Blood ?")}</div>
    </div>
    <div class="body">
      <div class="block">
        <div class="lbl">Known Allergies</div>
        <div class="allergy">${esc(p.allergies || "None reported")}</div>
        ${p.is_pregnant ? `<div class="preg">PREGNANT</div>` : ""}
      </div>
      <div class="block">
        <div class="lbl">Medical Conditions</div>
        <div>${esc(p.conditions || "None listed")}</div>
      </div>
      <div class="block">
        <div class="lbl">Active Medicines &amp; Supplements (${activeMeds.length})</div>
        <ul>${medsHtml}</ul>
      </div>
      <div class="block">
        <div class="lbl">Emergency Contact</div>
        <div style="font-weight:700;">${esc(p.emergency_contact || "Not provided")}</div>
        ${tel ? `<a class="call-btn" href="tel:${esc(tel)}">Call Emergency Contact (${esc(tel)})</a>` : ""}
      </div>
      ${p.doctor_name ? `<div class="block"><div class="lbl">Primary Doctor</div><div>${esc(p.doctor_name)}</div></div>` : ""}
    </div>
    <div class="foot">Read-only emergency summary • Updated ${esc(new Date(card.updated_at).toLocaleDateString())}</div>
  </div>
</body>
</html>`);
  } catch (err) {
    console.error("Emergency card view error:", err);
    res.status(500).send("<h2>Unable to load emergency card.</h2>");
  }
});
app.listen(port, () => {
  console.log(`Server running on port ${port}`);
});