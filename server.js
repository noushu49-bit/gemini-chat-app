import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const port = process.env.PORT || 3000;

const apiKey = process.env.GEMINI_API_KEY;
const sitePassword = process.env.SITE_PASSWORD;
const supabaseUrl = process.env.SUPABASE_URL;
const supabaseAnonKey = process.env.SUPABASE_ANON_KEY;

if (!apiKey) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  process.exit(1);
}
if (!supabaseUrl || !supabaseAnonKey) {
  console.error("Missing SUPABASE_URL or SUPABASE_ANON_KEY environment variable.");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey });

app.use(express.json({ limit: "12mb" }));

// Optional site-wide Basic Auth while testing (kept active if SITE_PASSWORD is set)
if (sitePassword) {
  app.use((req, res, next) => {
    const authHeader = req.headers.authorization || "";
    if (!authHeader.startsWith("Basic ")) {
      res.setHeader("WWW-Authenticate", 'Basic realm="MedSafe Platform"');
      return res.status(401).send("Authentication required");
    }
    const decoded = Buffer.from(authHeader.slice(6), "base64").toString("utf8");
    const [, password] = decoded.split(":");
    if (password !== sitePassword) {
      res.setHeader("WWW-Authenticate", 'Basic realm="MedSafe Platform"');
      return res.status(401).send("Invalid credentials");
    }
    next();
  });
}

app.use(express.static(path.join(__dirname, "public")));

// Expose ONLY public Supabase config to the browser
app.get("/api/config", (req, res) => {
  res.json({ supabaseUrl, supabaseAnonKey });
});

// 1. Extract Prescription
app.post("/api/extract-prescription", async (req, res) => {
  try {
    const { base64Data, mimeType } = req.body || {};
    if (!base64Data || !mimeType) {
      return res.status(400).json({ error: "Please upload a prescription image or PDF." });
    }

    const prompt = `
Extract patient and prescription details from this document.
Return ONLY valid JSON (no markdown fences) with this exact structure:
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
If a field is unreadable or missing, use an empty string "".
`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: [{ inlineData: { data: base64Data, mimeType } }, prompt],
    });

    const raw = (response.text || "")
      .trim()
      .replace(/^```json\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    const parsed = JSON.parse(raw);
    res.json({ extracted: parsed });
  } catch (err) {
    console.error("Prescription extract error:", err);
    res.status(500).json({ error: "Could not read prescription clearly. Try a sharper image or enter manually." });
  }
});

// 2. Extract Lab Report
app.post("/api/extract-lab", async (req, res) => {
  try {
    const { base64Data, mimeType } = req.body || {};
    if (!base64Data || !mimeType) {
      return res.status(400).json({ error: "Please upload a lab report image or PDF." });
    }

    const prompt = `
Extract key lab test results from this medical lab report.
Return ONLY valid JSON (no markdown fences) with this exact structure:
{
  "reportDate": "",
  "labName": "",
  "results": [
    { "test": "", "value": "", "unit": "", "flag": "" }
  ]
}
For "flag", use "High", "Low", "Normal", or "" if not shown on the report.
`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: [{ inlineData: { data: base64Data, mimeType } }, prompt],
    });

    const raw = (response.text || "")
      .trim()
      .replace(/^```json\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    const parsed = JSON.parse(raw);
    res.json({ extracted: parsed });
  } catch (err) {
    console.error("Lab extract error:", err);
    res.status(500).json({ error: "Could not read lab report clearly. Try a sharper image or enter manually." });
  }
});

// 3. Chronic-Care & GP Doctor Safety Analysis
app.post("/api/analyze", async (req, res) => {
  try {
    const { patient, meds, events, labs, newItem, historyNotes } = req.body || {};

    if ((!meds || meds.length === 0) && (!events || events.length === 0) && !newItem) {
      return res.status(400).json({ error: "Please add at least one medication, symptom/disease event, or new medicine." });
    }

    const prompt = `
You are a clinical medication-safety support assistant designed specifically for patients on chronic medications visiting a general practitioner (GP) who does not know their full specialist history.

Patient Profile: ${JSON.stringify(patient || {}, null, 2)}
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

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: prompt,
    });

    res.json({ result: response.text || "No response generated." });
  } catch (err) {
    console.error("Gemini error:", err);
    res.status(500).json({ error: "Failed to run safety analysis. Check server logs." });
  }
});

app.listen(port, () => {
  console.log(`Server running on port ${port}`);
});