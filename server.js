import express from "express";
import { GoogleGenAI } from "@google/genai";

const app = express();
const PORT = process.env.PORT || 3000;
const SITE_PASSWORD = process.env.SITE_PASSWORD;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

if (!SITE_PASSWORD) {
  console.error("Missing SITE_PASSWORD environment variable.");
  process.exit(1);
}
if (!GEMINI_API_KEY) {
  console.error("Missing GEMINI_API_KEY environment variable.");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey: GEMINI_API_KEY });

// HTTP Basic Auth: username is always "demo", password is SITE_PASSWORD
app.use((req, res, next) => {
  const header = req.headers.authorization || "";
  if (!header.startsWith("Basic ")) {
    res.set("WWW-Authenticate", 'Basic realm="Gemini Chat"');
    return res.status(401).send("Authentication required.");
  }

  const decoded = Buffer.from(header.slice(6), "base64").toString("utf8");
  const colonIndex = decoded.indexOf(":");
  const user = colonIndex >= 0 ? decoded.slice(0, colonIndex) : "";
  const pass = colonIndex >= 0 ? decoded.slice(colonIndex + 1) : "";

  if (user === "demo" && pass === SITE_PASSWORD) {
    return next();
  }

  res.set("WWW-Authenticate", 'Basic realm="Gemini Chat"');
  return res.status(401).send("Invalid username or password.");
});

app.use(express.json());
app.use(express.static("public"));

app.post("/api/chat", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) {
      return res.status(400).json({ error: "Message is required." });
    }

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: message,
    });

    res.json({ reply: response.text || "No response text returned." });
  } catch (err) {
    console.error("Gemini error:", err);
    res.status(500).json({ error: "Failed to talk to Gemini API." });
  }
});

app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});