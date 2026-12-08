# Study Master AI (স্টাডি মাস্টার এআই)

A mobile-first educational AI web application tailored for students in Classes 1–10. Built with React 19, TypeScript, Tailwind CSS, an Express full-stack backend, and the official Google Gemini SDK (`@google/genai`).

---

## 🌟 Key Features

1. **AI Tutor for Classes 1–10 (১ম থেকে ১০ম শ্রেণি)**:
   - Dynamic pedagogical adjustments tailored to primary (Classes 1–5), middle school (Classes 6–8), and secondary/SSC (Classes 9–10) levels.
   - Comprehensive curriculum coverage: Mathematics, General Science, English Grammar & Literature, Bengali, Bangladesh & Global Studies, ICT, and General Study Planning.

2. **Bilingual Support (বাংলা ও ইংরেজি)**:
   - Default language is Bengali with instant toggle to English.
   - Fully localized interface, terminology, buttons, and student prompts.

3. **Step-by-Step Mathematics Explanations**:
   - Structured math breakdowns: Problem Analysis (সমস্যা বিশ্লেষণ), Formulas (প্রয়োজনীয় সূত্রাবলি), Step-by-Step Work (বিস্তারিত সমাধান ধাপ), and Final Answer with Sanity Checks (চূড়ান্ত উত্তর ও টিপস).

4. **Textbook Image Understanding**:
   - Students can photograph or upload questions directly from textbooks or notebooks.
   - Powered by Gemini multimodal vision (`gemini-4-argon`) with automatic fallback.

5. **Deep Thinking Mode (`gemini-4-argon`)**:
   - High reasoning mode with `thinkingLevel: ThinkingLevel.HIGH` for complex proofs, multi-step math, and advanced physics/chemistry questions without restrictive token limits.

6. **Interactive Quiz & Practice Generator**:
   - Instant MCQ quiz generation based on any student class and syllabus topic.
   - Live option checking, instant feedback, explanations, and score tracking with celebratory ratings.

7. **Chapter Summaries & Revision Notes**:
   - 5-minute rapid revision digests, exam cheat sheets, and key concept bullet points.

8. **Chat History & Session Management**:
   - Preserves study sessions with class/subject tags, timestamps, and resume capability.
   - Clear chat with confirmation modal and copy-answer buttons with visual feedback.

9. **Robust Network & HTTP 503 Handling**:
   - Exponential backoff retry handler (up to 3 retries) for transient 503 or 429 service load errors.
   - Clear, friendly Bengali and English explanations when external services are unavailable.

10. **Google Search Grounding**:
    - Optional toggle to ground responses with web sources for live curriculum and factual data.

11. **Mobile-First & PWA Ready**:
    - Responsive mobile bottom bar navigation, large touch targets, PWA web app manifest (`manifest.json`), and standalone display mode ready for Android deployment (via Trusted Web Activity or Capacitor).

---

## 🚀 Environment Variables Setup

Ensure the following variables are defined in your `.env` file or environment:

```bash
# Required: Gemini API Key for AI operations (managed via AI Studio Secrets)
GEMINI_API_KEY="your-gemini-api-key-here"

# Optional: Port to run the server on (default: 3000)
PORT=3000

# Optional: Default AI Model (default: gemini-3.8-flash)
GEMINI_MODEL="gemini-3.8-flash"
```

> **Security Note:** The API key is securely accessed ONLY on the server side (`server.ts`). It is never bundled into client JavaScript, HTML, URLs, or browser local storage.

---

## 🛠️ Development & Running

```bash
# Install dependencies
npm install

# Run unit tests
npm test # or ./node_modules/.bin/tsx --test src/utils/logic.test.ts

# Start development full-stack server
npm run dev

# Build for production
npm run build

# Start production full-stack server
npm start
```

---

## 🌐 Production & Mobile App Deployment

### 1. Full-Stack Deployment (Cloud Run / Node Container)
Study Master AI is a full-stack Node.js Express + React SPA application:
- In production, running `npm start` serves both the backend API (`/api/chat`, `/api/config`, `/api/quiz/generate`) and the compiled frontend SPA from `dist/`.
- Ensure the production environment has `GEMINI_API_KEY` set as an environment variable or Secret.
- Cloud Run automatically injects `PORT=8080` (or custom port), which `server.ts` seamlessly binds to.
- If using an ingress or custom domain, set `APP_URL="https://your-domain.com"` so the frontend connects directly to the production backend.

### 2. Standalone PWA & Android Mobile App (Capacitor / TWA / APK)
- When compiled as an Android APK or running as an installed PWA on a custom origin, cross-origin API calls are supported via pre-configured CORS in `server.ts`.
- In `src/config/api.ts`, `API_BASE_URL` automatically resolves to `import.meta.env.APP_URL` or `import.meta.env.VITE_APP_URL`.
- If your mobile app frontend is bundled locally inside an APK (e.g., Capacitor running on `capacitor://localhost` or `http://localhost`), set `VITE_APP_URL="https://your-deployed-backend-url.run.app"` in your `.env.production` before running `npm run build`.

---

## 📱 Android Deployment Options

The project includes a Progressive Web App manifest (`public/manifest.json`), icons, and mobile-friendly viewport meta tags.
- **PWA Installation**: Open the website on an Android device via Chrome, tap **Add to Home screen** / **Install App**.
- **APK / Play Store**: Can be wrapped using **Bubblewrap (Trusted Web Activity)** or **Capacitor** to generate a native Android APK bundle.
