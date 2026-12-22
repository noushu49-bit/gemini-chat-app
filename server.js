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

if (!apiKey) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  process.exit(1);
}
if (!sitePassword) {
  console.error("Missing SITE_PASSWORD environment variable.");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey });

app.use(express.json({ limit: "1mb" }));

// HTTP Basic Auth (Username: demo, Password: SITE_PASSWORD)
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

app.use(express.static(path.join(__dirname, "public")));

app.post("/api/analyze", async (req, res) => {
  try {
    const { meds, newItem, symptom, labs, historyNotes } = req.body || {};

    if ((!meds || meds.length === 0) && !newItem && !symptom) {
      return res.status(400).json({ error: "Please add at least one medication, new prescription, or symptom." });
    }

    const prompt = `
You are a clinical medication-safety support assistant designed to help patients and general doctors catch:
1. Medication duplication (same active ingredient or overlapping drug class).
2. Drug-drug interactions (including chronic medications + new prescription).
3. Drug-vitamin/supplement interactions.
4. Drug-food / alcohol / beverage interactions.
5. Prescribing cascades (whether a new or acute symptom could actually be a side effect or interaction from an existing medication, suggesting questions the patient can ask their doctor about adjusting/switching a current drug instead of adding another medication).

Patient Data:
- Current Medications & Supplements: ${JSON.stringify(meds || [], null, 2)}
- New Medicine / Prescription Being Considered: ${newItem || "None"}
- New Symptom / Unusual Change: ${symptom || "None"}
- Recent Lab Results / Vitals: ${labs || "None"}
- Past History / Notes: ${historyNotes || "None"}

Respond clearly using these exact headings (use plain, easy-to-read bullet points):
1. **Risk Summary** (Low / Moderate / High / Urgent — with a 1-sentence reason)
2. **Duplicate Ingredients / Same-Class Overlap**
3. **Drug–Drug & Drug–Supplement Interactions**
4. **Drug–Food & Lifestyle Interactions**
5. **Could the Symptom Be Medication-Related? (Prescribing Cascade Check)**
6. **Questions to Ask the Doctor or Pharmacist**

Always include a brief disclaimer at the end reminding the user that this is educational decision support only and never to stop or change a prescription without a qualified doctor or pharmacist. Do not invent specific lab ranges if not provided.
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