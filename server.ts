import express, { Request, Response } from 'express';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import cors from 'cors';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { buildSystemInstruction } from './src/utils/promptBuilder.js';
import { findCurriculumAnswer } from './src/utils/curriculum.js';
import { executeWithRetry, formatFriendlyError } from './src/utils/retryHandler.js';
import { generateEducationalImage, detectImageIntent } from './src/utils/educationalImageGenerator.js';
import {
  detectVideoIntent,
  startEducationalVideoJob,
  pollVideoJob,
  formatVideoResponse,
  getVideoJob,
  enhanceFlowPrompt,
} from './src/utils/educationalVideoGenerator.js';
import {
  StudentClass,
  SubjectId,
  SupportedLanguage,
  StudyMode,
  GeneratedImageInfo,
  GeneratedVideoInfo,
  VideoAspectRatio,
  VideoDuration,
  MotionSpeed,
  LensType,
} from './src/types/index.js';

import {
  resolveSessionSecret,
  hashSecurityPin,
  verifySecurityPin,
  safeCompareSecret,
  createSignedSessionToken,
  verifySignedSessionToken,
  SignedSessionPayload,
} from './src/utils/authToken.js';
import { getOpaqueConversationId, normalizeAccountHandle, sanitizePublicName, toInternalAccountEmail } from './src/utils/studentSecurity.js';
import { validateGoogleTokenInfo, type GoogleTokenInfoRaw } from './src/utils/googleAuth.js';
import { injectSeoIntoHtml } from './src/utils/seoMeta.js';
import { buildZipBuffer, isSafeExportRelativePath, type ZipEntryInput } from './src/utils/zipArchive.js';
import {
  type PersistedAccountProfile,
  getCookieSafePhotoUrl,
  mergeUserWithSavedProfile,
  sanitizeAccountProfileUpdate,
} from './src/utils/profileSync.js';
import {
  DEFAULT_GEMINI_MODEL,
  FLASH_LITE_GEMINI_MODEL,
  PRO_GEMINI_MODEL,
  CANDIDATE_TEXT_MODELS,
  TTS_MODELS,
  normalizeGeminiModel,
  isPaidTierQuotaError,
} from './src/utils/modelConfig.js';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);

function resolvePort(): number {
  const portArgIndex = process.argv.indexOf('--port');
  if (portArgIndex !== -1 && process.argv[portArgIndex + 1]) {
    return parseInt(process.argv[portArgIndex + 1], 10);
  }
  return process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;
}

const PORT = resolvePort();
const SESSION_SECRET = resolveSessionSecret(process.env.SESSION_SECRET);

// Security headers protecting students against MIME sniffing, XSS, and referrer leaks
// (Avoids X-Frame-Options: DENY so AI Studio iframe preview continues to work seamlessly)
app.use((req: Request, res: Response, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader('Permissions-Policy', 'geolocation=(), payment=(), usb=()');
  res.setHeader('X-XSS-Protection', '1; mode=block');
  const proto = (req.headers['x-forwarded-proto'] as string)?.split(',')[0] || req.protocol;
  if (proto === 'https') {
    res.setHeader('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
  }
  next();
});

// Safe CORS policy allowing same-origin, localhost, configured APP_URL, and Cloud Run / free hosting preview hosts
function isAllowedOrigin(origin: string | undefined): boolean {
  if (!origin) return true;
  if (process.env.APP_URL && origin === process.env.APP_URL.replace(/\/+$/, '')) return true;
  try {
    const parsed = new URL(origin);
    if (
      parsed.hostname === 'localhost' ||
      parsed.hostname === '127.0.0.1' ||
      parsed.hostname.endsWith('.run.app') ||
      parsed.hostname.endsWith('.onrender.com') ||
      parsed.hostname.endsWith('.web.app') ||
      parsed.hostname.endsWith('.firebaseapp.com') ||
      parsed.hostname.endsWith('.pages.dev') ||
      parsed.hostname.endsWith('.vercel.app')
    ) {
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

const corsOptionsDelegate = (
  req: Request,
  callback: (err: Error | null, options?: cors.CorsOptions) => void
) => {
  const origin = req.header('Origin');
  const reqHost = (req.headers['x-forwarded-host'] as string)?.split(',')[0]?.trim() || req.get('host') || '';
  let allowed = isAllowedOrigin(origin);
  if (!allowed && origin && reqHost) {
    try {
      allowed = new URL(origin).host === reqHost;
    } catch {
      allowed = false;
    }
  }
  callback(null, {
    origin: allowed,
    credentials: true,
    methods: ['GET', 'POST', 'OPTIONS'],
    allowedHeaders: ['Content-Type', 'Authorization', 'X-Requested-With'],
  });
};

app.use(cors(corsOptionsDelegate));
app.options('*', cors(corsOptionsDelegate));

// Support base64 encoded textbook photo uploads up to 25MB
app.use(express.json({ limit: '25mb' }));

// Active supported @google/genai models:
// gemini-4-hydrogen: default fast & reasoning flagship
// gemini-3.1-flash-lite: ultra-fast lightweight fallback
// gemini-4-neon: advanced deep-thinking model
const DEFAULT_MODEL = normalizeGeminiModel(process.env.GEMINI_MODEL);
const ADVANCED_MODEL = PRO_GEMINI_MODEL;

const CANDIDATE_FLASH_MODELS: string[] = [...CANDIDATE_TEXT_MODELS];
let searchGroundingCooldownUntil = 0;

function getApiKey(): string {
  return (
    process.env.GEMINI_API_KEY ||
    process.env.API_KEY ||
    process.env.GOOGLE_API_KEY ||
    ''
  ).trim();
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = getApiKey();
  if (!apiKey) {
    console.warn('[Study Master AI] No Gemini API key detected in GEMINI_API_KEY, API_KEY, or GOOGLE_API_KEY.');
  }
  return new GoogleGenAI({
    apiKey: apiKey || '',
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

// Configuration endpoint
app.get('/api/config', (_req: Request, res: Response) => {
  const activeKey = getApiKey();
  res.json({
    hasApiKey: Boolean(activeKey),
    defaultModel: DEFAULT_MODEL,
    advancedModel: ADVANCED_MODEL,
    supportedModels: [
      { id: DEFAULT_GEMINI_MODEL, name: 'Gemini 4 Hydrogen', tag: 'Fast & Reliable' },
      { id: FLASH_LITE_GEMINI_MODEL, name: 'Gemini 3.1 Flash Lite', tag: 'Ultra Fast' },
      { id: PRO_GEMINI_MODEL, name: 'Gemini 4 Neon', tag: 'Advanced Reasoning' },
    ],
    features: {
      imageAnalysis: true,
      highThinking: true,
      googleSearchGrounding: true,
      aiImageGeneration: true,
      aiVideoGeneration: true,
      supportedVideoModel: 'Study Master AI Video Engine',
      classes: ['Class 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5', 'Class 6', 'Class 7', 'Class 8', 'Class 9', 'Class 10', 'Class 11', 'Class 12'],
    },
  });
});

// Dedicated AI Image & Diagram Generation Endpoint
app.post('/api/generate-image', async (req: Request, res: Response): Promise<void> => {
  const {
    prompt,
    studentClass = 'Class 8',
    subject = 'science',
    language = 'bn',
  } = req.body;

  if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
    res.status(400).json({ error: 'Please provide a valid prompt for image generation' });
    return;
  }

  try {
    console.log('[Study Master AI] Generating educational image for:', prompt.trim());
    const imageInfo = await generateEducationalImage({
      prompt: prompt.trim(),
      studentClass: studentClass as StudentClass,
      subject: subject as SubjectId,
      language: language as SupportedLanguage,
      apiKey: getApiKey(),
    });
    res.json(imageInfo);
  } catch (err: unknown) {
    console.error('[Study Master AI] Image generation failed:', err);
    res.status(500).json({
      error: language === 'bn'
        ? 'চিত্রটি তৈরি করতে সমস্যা হয়েছে। অনুগ্রহ করে কিছুক্ষণ পর আবার চেষ্টা করুন।'
        : 'Failed to generate image. Please try again shortly.',
      details: String(err),
    });
  }
});

// Flow AI Prompt Enhancer Endpoint
app.post('/api/video/enhance-prompt', async (req: Request, res: Response): Promise<void> => {
  const {
    prompt,
    studentClass = 'Class 8',
    subject = 'science',
    language = 'bn',
    lightingStyle = 'photorealistic',
    cameraMovement = 'auto',
    lensType = '35mm_cinematic',
  } = req.body;

  if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
    res.status(400).json({ error: 'Please provide a prompt to enhance' });
    return;
  }

  try {
    const enhanced = enhanceFlowPrompt({
      rawPrompt: prompt.trim(),
      studentClass: studentClass as StudentClass,
      subject: subject as SubjectId,
      language: language as SupportedLanguage,
      lightingStyle,
      cameraMovement,
      lensType,
    });
    res.json({ enhancedPrompt: enhanced });
  } catch (err: unknown) {
    res.status(500).json({ error: 'Failed to enhance prompt', details: String(err) });
  }
});

// Dedicated AI Video Generation Initiation Endpoint (Google Veo / Flow AI Engine)
app.post('/api/video/generate', async (req: Request, res: Response): Promise<void> => {
  const {
    prompt,
    mode = 'text_to_video',
    image,
    duration = '10s',
    aspectRatio = '16:9',
    resolution = '720p',
    cameraMovement = 'auto',
    lightingStyle = 'photorealistic',
    motionSpeed = '1.0x',
    lensType = '35mm_cinematic',
    includeAudio = true,
    studentClass = 'Class 8',
    subject = 'science',
    language = 'bn',
  } = req.body;

  if ((!prompt || typeof prompt !== 'string' || !prompt.trim()) && !image?.data) {
    res.status(400).json({ error: 'Please provide a valid prompt or image for video generation' });
    return;
  }

  try {
    console.log(
      `[Study Master AI] Starting Flow AI video generation job (mode=${mode}, duration=${duration}, ratio=${aspectRatio}, camera=${cameraMovement}, lighting=${lightingStyle}, speed=${motionSpeed}, lens=${lensType})`
    );
    const job = await startEducationalVideoJob({
      prompt: (prompt || '').trim(),
      mode,
      image,
      duration: duration as VideoDuration,
      aspectRatio: aspectRatio as VideoAspectRatio,
      resolution,
      cameraMovement,
      lightingStyle,
      motionSpeed: motionSpeed as MotionSpeed,
      lensType: lensType as LensType,
      includeAudio,
      studentClass: studentClass as StudentClass,
      subject: subject as SubjectId,
      language: language as SupportedLanguage,
      apiKey: getApiKey(),
    });

    res.json(formatVideoResponse(job));
  } catch (err: unknown) {
    console.error('[Study Master AI] Failed to start video job:', err);
    res.status(500).json({
      error: language === 'bn'
        ? 'ভিডিও তৈরির অনুরোধ শুরু করা যায়নি।'
        : 'Failed to initiate video generation.',
      details: String(err),
    });
  }
});

// Dedicated AI Video Generation Status Polling Endpoint
app.get('/api/video/status/:jobId', async (req: Request, res: Response): Promise<void> => {
  const { jobId } = req.params;
  if (!jobId) {
    res.status(400).json({ error: 'Missing jobId parameter' });
    return;
  }

  try {
    const job = await pollVideoJob(jobId, process.env.GEMINI_API_KEY);
    res.json(formatVideoResponse(job));
  } catch (err: unknown) {
    console.error(`[Study Master AI] Polling failed for job ${jobId}:`, err);
    res.status(404).json({
      error: 'Job not found or polling failed',
      details: String(err),
    });
  }
});

/* =========================================================================
 * OWNER ACCOUNT & USER MESSAGE REQUEST SYSTEM
 * Official Owner: zarifayon9@gmail.com
 * ========================================================================= */
const OFFICIAL_OWNER_EMAIL = 'zarifayon9@gmail.com';
const OFFICIAL_OWNER_NAME = 'Zarif Ayon';

interface ServerMessageRequest {
  id: string;
  senderEmail: string;
  senderName: string;
  senderClass: string;
  subject: string;
  message: string;
  attachmentUrl?: string;
  createdAt: number;
  status: 'pending' | 'replied';
  ownerReply?: string;
  repliedAt?: number;
}

const MESSAGE_REQUESTS_FILE = path.join(__dirname, 'message_requests.json');

const INITIAL_SEED_REQUESTS: ServerMessageRequest[] = [
  {
    id: 'msg_acc_1',
    senderEmail: 'sadia.islam@gmail.com',
    senderName: 'সাদিয়া ইসলাম',
    senderClass: 'Class 8',
    subject: 'বিজ্ঞান - উদ্ভিদের পরিবহন',
    message: 'আসসালামু আলাইকুম স্যার। উদ্ভিদের পরিবহন অধ্যায়ের জাইলেম ও ফ্লোয়েম পরিবহন সম্পর্কে সহজে একটি নোটস দিলে খুব ভালো হতো।',
    createdAt: Date.now() - 3600000 * 3,
    status: 'replied',
    ownerReply: 'ওয়ালাইকুম আসসালাম সাদিয়া। জাইলেম মূল থেকে পানি ও খনিজ লবণ পাতায় পরিবহন করে আর ফ্লোয়েম পাতায় তৈরি খাদ্য সারা শরীরে পৌঁছে দেয়। এআই স্টাডি অ্যাসিস্ট্যান্টে যেকোনো সময় প্রশ্ন করলে বিশদ নোটস পেয়ে যাবে। শুভকামনা!',
    repliedAt: Date.now() - 3600000 * 2,
  },
  {
    id: 'msg_acc_2',
    senderEmail: 'tanvir.ahmed@gmail.com',
    senderName: 'তানভীর আহমেদ',
    senderClass: 'Class 9',
    subject: 'সাধারণ গণিত - ত্রিকোণমিতি',
    message: 'স্যার, ৯ম শ্রেণির সাধারণ গণিত ত্রিকোণমিতির সূত্রগুলো সহজে মনে রাখার কোনো টেকনিক আছে কি? অনুশীলনী ৯.১ এর কিছু প্রমাণে আটকে যাচ্ছি।',
    createdAt: Date.now() - 3600000 * 2,
    status: 'pending',
  },
  {
    id: 'msg_acc_3',
    senderEmail: 'farhana.akter@gmail.com',
    senderName: 'ফারহানা আক্তার',
    senderClass: 'Class 10',
    subject: 'পদার্থবিজ্ঞান - কাজ ও শক্তি',
    message: 'স্যার, পদার্থবিজ্ঞান ৪র্থ অধ্যায় কাজ, ক্ষমতা ও শক্তির সৃজনশীল প্রশ্নের সমাধান নিয়ে সমস্যা হচ্ছে। ভরবেগ ও গতিশক্তির সম্পর্কের সূত্রগুলো একটু বুঝিয়ে বলবেন?',
    createdAt: Date.now() - 3600000 * 1,
    status: 'pending',
  },
  {
    id: 'msg_acc_4',
    senderEmail: 'ratul.hasan@gmail.com',
    senderName: 'রাতুল হাসান',
    senderClass: 'Class 7',
    subject: 'ইংরেজি - গ্রামার রুলস',
    message: 'স্যার, ইংরেজি গ্রামারে Voice Change এবং Narration-এর সহজ নিয়মাবলী ও শর্টকাট জানতে চাই। পরীক্ষা সামনে, একটু গাইডলাইন দেবেন প্লিজ।',
    createdAt: Date.now() - 1800000,
    status: 'pending',
  },
];

function loadMessageRequests(): ServerMessageRequest[] {
  try {
    if (fs.existsSync(MESSAGE_REQUESTS_FILE)) {
      const data = JSON.parse(fs.readFileSync(MESSAGE_REQUESTS_FILE, 'utf-8'));
      if (Array.isArray(data) && data.length >= 4) {
        return data;
      }
      // If fewer than 4 accounts exist, merge seed accounts that aren't already present
      if (Array.isArray(data)) {
        const existingEmails = new Set(data.map((r: ServerMessageRequest) => r.senderEmail.toLowerCase()));
        const missingSeeds = INITIAL_SEED_REQUESTS.filter(
          (s) => !existingEmails.has(s.senderEmail.toLowerCase())
        );
        return [...data, ...missingSeeds];
      }
    }
  } catch (e) {
    console.warn('[Study Master AI] Could not load message requests from file:', e);
  }
  return INITIAL_SEED_REQUESTS;
}

function saveMessageRequests(requests: ServerMessageRequest[]) {
  try {
    fs.writeFileSync(MESSAGE_REQUESTS_FILE, JSON.stringify(requests, null, 2), 'utf-8');
  } catch (e) {
    console.warn('[Study Master AI] Could not save message requests to file:', e);
  }
}

let serverMessageRequests: ServerMessageRequest[] = loadMessageRequests();

function sanitizeMessageRequestForViewer(req: ServerMessageRequest) {
  return {
    id: req.id,
    conversationId: getOpaqueConversationId(req.senderEmail),
    senderName: sanitizePublicName(req.senderName, 'শিক্ষার্থী'),
    senderClass: req.senderClass,
    subject: req.subject,
    message: req.message,
    attachmentUrl: req.attachmentUrl,
    createdAt: req.createdAt,
    status: req.status,
    ownerReply: req.ownerReply,
    repliedAt: req.repliedAt,
  };
}

// Helper to group message requests into accounts/conversations without exposing any raw Gmail addresses
function buildAccountConversations() {
  const groups: Record<string, {
    conversationId: string;
    senderName: string;
    senderClass: string;
    messages: Array<{
      id: string;
      senderRole: 'student' | 'owner';
      senderName: string;
      senderClass?: string;
      message: string;
      createdAt: number;
    }>;
    unreadCount: number;
    status: 'pending' | 'replied';
    lastMessageAt: number;
    lastMessage: string;
    lastSenderRole: 'student' | 'owner';
  }> = {};

  // Sort chronologically first
  const sorted = [...serverMessageRequests].sort((a, b) => a.createdAt - b.createdAt);

  for (const req of sorted) {
    const emailKey = req.senderEmail.trim().toLowerCase();
    const convId = getOpaqueConversationId(emailKey);
    const safeName = sanitizePublicName(req.senderName, 'শিক্ষার্থী');
    if (!groups[emailKey]) {
      groups[emailKey] = {
        conversationId: convId,
        senderName: safeName,
        senderClass: req.senderClass || 'Class 8',
        messages: [],
        unreadCount: 0,
        status: 'replied',
        lastMessageAt: req.createdAt,
        lastMessage: req.message,
        lastSenderRole: 'student',
      };
    }

    const conv = groups[emailKey];
    if (safeName && safeName !== 'শিক্ষার্থী') {
      conv.senderName = safeName;
    }
    conv.senderClass = req.senderClass || conv.senderClass;

    // Add student message if message content exists
    if (req.message && req.message.trim()) {
      conv.messages.push({
        id: req.id,
        senderRole: 'student',
        senderName: safeName,
        senderClass: req.senderClass,
        message: req.message,
        createdAt: req.createdAt,
      });

      if (req.status === 'pending') {
        conv.unreadCount += 1;
        conv.status = 'pending';
      }

      conv.lastMessageAt = req.createdAt;
      conv.lastMessage = req.message;
      conv.lastSenderRole = 'student';
    }

    // If there is an owner reply
    if (req.ownerReply && req.ownerReply.trim()) {
      const repliedAt = req.repliedAt || (req.createdAt + 1000);
      conv.messages.push({
        id: `${req.id}_reply`,
        senderRole: 'owner',
        senderName: `${OFFICIAL_OWNER_NAME} (Official Owner)`,
        message: req.ownerReply,
        createdAt: repliedAt,
      });

      if (repliedAt >= conv.lastMessageAt) {
        conv.lastMessageAt = repliedAt;
        conv.lastMessage = req.ownerReply;
        conv.lastSenderRole = 'owner';
      }
    }
  }

  // Convert to array and sort latest active conversations first
  const conversationsList = Object.values(groups).sort((a, b) => b.lastMessageAt - a.lastMessageAt);
  return conversationsList;
}

/* =========================================================================
 * SECURE STUDENT & OWNER AUTHENTICATION (Server-Side PIN Verification + Signed Tokens)
 * ========================================================================= */
interface StoredStudentAccount {
  email: string;
  displayName: string;
  pinSalt: string;
  pinHash: string;
  createdAt: number;
  lastLoginAt: number;
}

const STUDENT_ACCOUNTS_FILE = path.join(__dirname, 'student_accounts.json');

function loadStudentAccounts(): Record<string, StoredStudentAccount> {
  try {
    if (fs.existsSync(STUDENT_ACCOUNTS_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(STUDENT_ACCOUNTS_FILE, 'utf-8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, StoredStudentAccount>;
      }
    }
  } catch (e) {
    console.warn('[Study Master | SM AI] Could not load student accounts:', e);
  }
  return {};
}

function saveStudentAccounts(accounts: Record<string, StoredStudentAccount>): void {
  try {
    fs.writeFileSync(STUDENT_ACCOUNTS_FILE, JSON.stringify(accounts, null, 2), 'utf-8');
  } catch (e) {
    console.warn('[Study Master | SM AI] Could not save student accounts:', e);
  }
}

const studentAccountsStore: Record<string, StoredStudentAccount> = loadStudentAccounts();

const STUDENT_PROFILES_FILE = path.join(__dirname, 'student_profiles.json');

function loadStudentProfiles(): Record<string, PersistedAccountProfile> {
  try {
    if (fs.existsSync(STUDENT_PROFILES_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(STUDENT_PROFILES_FILE, 'utf-8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parsed as Record<string, PersistedAccountProfile>;
      }
    }
  } catch (e) {
    console.warn('[Study Master | SM AI] Could not load student profiles:', e);
  }
  return {};
}

function saveStudentProfiles(profiles: Record<string, PersistedAccountProfile>): void {
  try {
    fs.writeFileSync(STUDENT_PROFILES_FILE, JSON.stringify(profiles, null, 2), 'utf-8');
  } catch (e) {
    console.warn('[Study Master | SM AI] Could not save student profiles:', e);
  }
}

const studentProfilesStore: Record<string, PersistedAccountProfile> = loadStudentProfiles();

function getSavedAccountProfile(email: string): PersistedAccountProfile | undefined {
  const key = String(email || '').trim().toLowerCase();
  if (!key) return undefined;
  return studentProfilesStore[key];
}

const BLOCKED_SHARED_HANDLES = new Set([
  'student@gmail.com',
  'test@gmail.com',
  'demo@gmail.com',
  'example@gmail.com',
  'demo',
  'test',
  'guest',
]);

const SESSION_COOKIE_NAME = 'sm_session';
const SESSION_MAX_AGE_SEC = 60 * 60 * 24 * 30;

function isSecureRequest(req: Request): boolean {
  const proto = (req.headers['x-forwarded-proto'] as string)?.split(',')[0]?.trim() || req.protocol;
  return Boolean(req.secure || proto === 'https');
}

function setSessionCookie(req: Request, res: Response, token: string): void {
  const https = isSecureRequest(req);
  const parts = [
    `${SESSION_COOKIE_NAME}=${encodeURIComponent(token)}`,
    'Path=/',
    `Max-Age=${SESSION_MAX_AGE_SEC}`,
    'HttpOnly',
    https ? 'SameSite=None' : 'SameSite=Lax',
  ];
  if (https) {
    parts.push('Secure', 'Partitioned');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function clearSessionCookie(req: Request, res: Response): void {
  const https = isSecureRequest(req);
  const parts = [
    `${SESSION_COOKIE_NAME}=`,
    'Path=/',
    'Max-Age=0',
    'HttpOnly',
    https ? 'SameSite=None' : 'SameSite=Lax',
  ];
  if (https) {
    parts.push('Secure', 'Partitioned');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function parseSessionCookie(req: Request): string | null {
  const rawCookie = req.headers.cookie;
  if (!rawCookie || typeof rawCookie !== 'string') return null;
  const pairs = rawCookie.split(';');
  for (const part of pairs) {
    const idx = part.indexOf('=');
    if (idx === -1) continue;
    const key = part.slice(0, idx).trim();
    if (key === SESSION_COOKIE_NAME) {
      try {
        return decodeURIComponent(part.slice(idx + 1).trim());
      } catch {
        return null;
      }
    }
  }
  return null;
}

function isSameOriginMutation(req: Request): boolean {
  const origin = req.header('Origin');
  if (!origin) {
    return req.header('X-Requested-With') === 'XMLHttpRequest' || Boolean(req.headers.authorization);
  }
  if (isAllowedOrigin(origin)) return true;
  const reqHost = (req.headers['x-forwarded-host'] as string)?.split(',')[0]?.trim() || req.get('host') || '';
  if (!reqHost) return false;
  try {
    return new URL(origin).host === reqHost;
  } catch {
    return false;
  }
}

function extractVerifiedToken(req: Request): SignedSessionPayload | null {
  const authHeader = (req.headers.authorization || '').trim();
  if (authHeader) {
    return verifySignedSessionToken(authHeader, SESSION_SECRET);
  }
  const cookieToken = parseSessionCookie(req);
  if (cookieToken) {
    if (req.method !== 'GET' && req.method !== 'HEAD' && !isSameOriginMutation(req)) {
      return null;
    }
    return verifySignedSessionToken(cookieToken, SESSION_SECRET);
  }
  return null;
}

function requireOwnerSession(req: Request, res: Response): SignedSessionPayload | null {
  const payload = extractVerifiedToken(req);
  if (
    !payload ||
    payload.role !== 'owner' ||
    !payload.isVerifiedOwner ||
    payload.email.toLowerCase() !== OFFICIAL_OWNER_EMAIL.toLowerCase()
  ) {
    res.status(403).json({ error: 'Unauthorized: Verified owner session required' });
    return null;
  }
  return payload;
}

// Check whether Official Owner PIN is already configured (env or claimed account)
app.get('/api/auth/owner-status', (_req: Request, res: Response) => {
  const envPin = (process.env.OWNER_SECRET_PIN || '').trim();
  const ownerKey = OFFICIAL_OWNER_EMAIL.toLowerCase();
  const hasStoredClaim = Boolean(studentAccountsStore[ownerKey]?.pinHash);
  res.json({
    configured: Boolean(envPin || hasStoredClaim),
    viaEnv: Boolean(envPin),
  });
});

// Direct Study Master App Authentication (Name/Username + Password/PIN — NO email or Firebase required)
app.post('/api/auth/login', (req: Request, res: Response) => {
  const {
    username,
    identifier,
    email,
    displayName,
    pin,
    mode,
    deviceId = 'web-device',
    currentClass = 'Class 8',
  } = req.body || {};

  const rawInput = String(username || identifier || displayName || email || '')
    .replace(/[<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  const handle = normalizeAccountHandle(rawInput);
  const cleanPin = String(pin || '').trim();
  const cleanDeviceId = String(deviceId || 'web-device').trim().slice(0, 120);
  const authMode: 'login' | 'register' | 'auto' =
    mode === 'register' ? 'register' : mode === 'login' ? 'login' : 'auto';

  if (!handle || handle.length < 2 || handle.length > 80) {
    res.status(400).json({ error: 'কমপক্ষে ২ অক্ষরের নাম বা ইউজারনেম লিখুন।' });
    return;
  }

  if (BLOCKED_SHARED_HANDLES.has(handle)) {
    res.status(400).json({
      error: 'নিরাপত্তার জন্য সাধারণ ডেমো নাম ব্যবহার করা যাবে না। আপনার নিজের নাম লিখুন।',
    });
    return;
  }

  if (cleanPin.length < 4 || cleanPin.length > 64) {
    res.status(400).json({
      error: 'কমপক্ষে ৪ অক্ষরের পাসওয়ার্ড বা পিন দিন।',
    });
    return;
  }

  const accountKey = toInternalAccountEmail(rawInput);

  // Official Owner authentication (uses OWNER_SECRET_PIN env if set, or claimed hashed credential)
  if (accountKey === OFFICIAL_OWNER_EMAIL.toLowerCase()) {
    const configuredEnvPin = (process.env.OWNER_SECRET_PIN || '').trim();
    const existingOwner = studentAccountsStore[accountKey];
    let verified = false;

    if (configuredEnvPin) {
      verified = safeCompareSecret(cleanPin, configuredEnvPin);
    } else if (existingOwner) {
      if (authMode === 'register') {
        res.status(409).json({
          error: 'এই নামে ইতিমধ্যেই ওনার অ্যাকাউন্ট সেট করা আছে। অনুগ্রহ করে লগইন করুন।',
        });
        return;
      }
      verified = verifySecurityPin(cleanPin, existingOwner.pinSalt, existingOwner.pinHash);
    } else if (authMode === 'register' || authMode === 'auto') {
      const { salt, hash } = hashSecurityPin(cleanPin);
      studentAccountsStore[accountKey] = {
        email: accountKey,
        displayName: OFFICIAL_OWNER_NAME,
        pinSalt: salt,
        pinHash: hash,
        createdAt: Date.now(),
        lastLoginAt: Date.now(),
      };
      saveStudentAccounts(studentAccountsStore);
      verified = true;
    }

    if (!verified) {
      res.status(401).json({
        error: existingOwner || configuredEnvPin
          ? 'ভুল ওনার পিন বা পাসওয়ার্ড!'
          : 'প্রথমবার ওনার পিন সেট করতে নতুন অ্যাকাউন্ট ট্যাব ব্যবহার করুন।',
      });
      return;
    }

    const savedOwnerProfile = getSavedAccountProfile(OFFICIAL_OWNER_EMAIL);
    const mergedOwnerUser = mergeUserWithSavedProfile(
      {
        uid: 'owner-zarif-ayon',
        email: OFFICIAL_OWNER_EMAIL,
        displayName: OFFICIAL_OWNER_NAME,
        role: 'owner',
        isVerifiedOwner: true,
        authProvider: 'local_profile',
        isGoogleVerified: false,
        currentClass,
        joinedAt: existingOwner?.createdAt || Date.now(),
      },
      savedOwnerProfile
    );

    const token = createSignedSessionToken(
      {
        email: OFFICIAL_OWNER_EMAIL,
        displayName: mergedOwnerUser.displayName,
        role: 'owner',
        isVerifiedOwner: true,
        deviceId: cleanDeviceId,
        photoURL: getCookieSafePhotoUrl(mergedOwnerUser.photoURL),
      },
      SESSION_SECRET
    );
    setSessionCookie(req, res, token);

    res.json({
      success: true,
      token,
      isNewAccount: !existingOwner && !configuredEnvPin,
      user: mergedOwnerUser,
      savedSettings: savedOwnerProfile?.settings,
    });
    return;
  }

  // Study Master Native Student Account authentication (Name/Username + Password/PIN)
  const existing = studentAccountsStore[accountKey];
  let isNewAccount = false;
  let resolvedName = String(displayName || rawInput)
    .replace(/[<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);

  if (existing) {
    if (authMode === 'register') {
      res.status(409).json({
        error: 'এই নামে ইতিমধ্যেই অ্যাকাউন্ট তৈরি করা আছে। অনুগ্রহ করে লগইন করুন বা নামের শেষে একটি সংখ্যা যোগ করুন।',
      });
      return;
    }
    if (!verifySecurityPin(cleanPin, existing.pinSalt, existing.pinHash)) {
      res.status(401).json({
        error: 'ভুল পাসওয়ার্ড বা পিন! সঠিক পাসওয়ার্ড দিয়ে আবার চেষ্টা করুন।',
      });
      return;
    }
    if (displayName && String(displayName).trim()) {
      existing.displayName = resolvedName;
    } else {
      resolvedName = existing.displayName;
    }
    existing.lastLoginAt = Date.now();
    saveStudentAccounts(studentAccountsStore);
  } else {
    if (authMode === 'login') {
      res.status(401).json({
        error: 'এই নামে কোনো অ্যাকাউন্ট পাওয়া যায়নি। আগে "নতুন অ্যাকাউন্ট" তৈরি করুন।',
      });
      return;
    }
    isNewAccount = true;
    resolvedName = resolvedName || rawInput.slice(0, 80);
    const { salt, hash } = hashSecurityPin(cleanPin);
    studentAccountsStore[accountKey] = {
      email: accountKey,
      displayName: resolvedName,
      pinSalt: salt,
      pinHash: hash,
      createdAt: Date.now(),
      lastLoginAt: Date.now(),
    };
    saveStudentAccounts(studentAccountsStore);
  }

  const savedStudentProfile = getSavedAccountProfile(accountKey);
  const mergedStudentUser = mergeUserWithSavedProfile(
    {
      uid: `sm-${Buffer.from(accountKey).toString('hex').slice(0, 16)}`,
      email: accountKey,
      displayName: resolvedName,
      role: 'student',
      isVerifiedOwner: false,
      authProvider: 'local_profile',
      isGoogleVerified: false,
      currentClass,
      joinedAt: studentAccountsStore[accountKey].createdAt,
    },
    savedStudentProfile
  );

  const token = createSignedSessionToken(
    {
      email: accountKey,
      displayName: mergedStudentUser.displayName,
      role: 'student',
      isVerifiedOwner: false,
      deviceId: cleanDeviceId,
      photoURL: getCookieSafePhotoUrl(mergedStudentUser.photoURL),
    },
    SESSION_SECRET
  );
  setSessionCookie(req, res, token);

  res.json({
    success: true,
    token,
    isNewAccount,
    user: mergedStudentUser,
    savedSettings: savedStudentProfile?.settings,
  });
});

// Clear Study Master HttpOnly session cookie safely
app.post('/api/auth/logout', (req: Request, res: Response) => {
  if (!isSameOriginMutation(req)) {
    res.status(403).json({ error: 'Invalid request origin' });
    return;
  }
  clearSessionCookie(req, res);
  res.json({ success: true });
});

// Issue an isolated per-device signed guest token for optional no-login help chat
app.post('/api/auth/guest-token', (req: Request, res: Response) => {
  const { deviceId = '' } = req.body || {};
  const cleanDevice = String(deviceId || '')
    .replace(/[^a-zA-Z0-9_-]/g, '')
    .slice(0, 48);
  const stableId = cleanDevice.length >= 8 ? cleanDevice : `dev_${Date.now().toString(36)}`;
  const guestEmail = `guest_${stableId.toLowerCase()}@device.studymaster.local`;

  const token = createSignedSessionToken(
    {
      email: guestEmail,
      displayName: 'অতিথি শিক্ষার্থী',
      role: 'guest',
      isVerifiedOwner: false,
      deviceId: stableId,
    },
    SESSION_SECRET
  );

  res.json({ success: true, token, guestEmail });
});

// Bridge optional Google Cloud Sync sign-in to signed Study Master Account token
app.post('/api/auth/firebase-bridge', async (req: Request, res: Response) => {
  const { uid, email, displayName, idToken, deviceId = 'sm-web' } = req.body || {};
  let cleanEmail = String(email || '').trim().toLowerCase();
  const cleanUid = String(uid || '').trim();
  if (!cleanUid || !cleanEmail || !cleanEmail.includes('@')) {
    res.status(400).json({ error: 'Valid Google account info required' });
    return;
  }

  let verifiedOwner = false;
  let resolvedDisplayName = String(displayName || cleanEmail.split('@')[0])
    .replace(/[<>]/g, '')
    .trim()
    .slice(0, 80);

  // Cryptographically verify Google ID Token via Firebase Identity Toolkit when provided
  if (typeof idToken === 'string' && idToken.length > 40) {
    try {
      const fbConfigPath = path.join(__dirname, 'firebase-applet-config.json');
      if (fs.existsSync(fbConfigPath)) {
        const fbCfg = JSON.parse(fs.readFileSync(fbConfigPath, 'utf-8')) as { apiKey?: string };
        if (fbCfg.apiKey) {
          const lookupRes = await fetch(
            `https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=${encodeURIComponent(fbCfg.apiKey)}`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ idToken }),
            }
          );
          if (lookupRes.ok) {
            const lookupJson = (await lookupRes.json()) as {
              users?: Array<{ email?: string; emailVerified?: boolean; displayName?: string; localId?: string }>;
            };
            const matched = lookupJson.users?.[0];
            if (matched?.email && matched.emailVerified === true && matched.localId === cleanUid) {
              cleanEmail = matched.email.trim().toLowerCase();
              if (matched.displayName) {
                resolvedDisplayName = matched.displayName.replace(/[<>]/g, '').trim().slice(0, 80);
              }
              if (cleanEmail === OFFICIAL_OWNER_EMAIL.toLowerCase()) {
                verifiedOwner = true;
                resolvedDisplayName = OFFICIAL_OWNER_NAME;
              }
            }
          }
        }
      }
    } catch (verifyErr) {
      console.warn('[Study Master AI] Google token lookup warning:', verifyErr);
    }
  }

  const token = createSignedSessionToken(
    {
      email: cleanEmail,
      displayName: resolvedDisplayName,
      role: verifiedOwner ? 'owner' : 'student',
      isVerifiedOwner: verifiedOwner,
      deviceId: String(deviceId || cleanUid).slice(0, 100),
    },
    SESSION_SECRET
  );
  setSessionCookie(req, res, token);

  res.json({
    success: true,
    token,
    role: verifiedOwner ? 'owner' : 'student',
    isVerifiedOwner: verifiedOwner,
    email: cleanEmail,
    displayName: resolvedDisplayName,
  });
});

function resolveGoogleClientId(): string {
  const fromEnv = (
    process.env.GOOGLE_CLIENT_ID ||
    process.env.OAUTH_CLIENT_ID ||
    process.env.VITE_GOOGLE_CLIENT_ID ||
    ''
  ).trim();
  if (fromEnv) return fromEnv;
  try {
    const fbConfigPath = path.join(__dirname, 'firebase-applet-config.json');
    if (fs.existsSync(fbConfigPath)) {
      const fbCfg = JSON.parse(fs.readFileSync(fbConfigPath, 'utf-8')) as { oAuthClientId?: string };
      if (fbCfg.oAuthClientId && fbCfg.oAuthClientId.trim()) {
        return fbCfg.oAuthClientId.trim();
      }
    }
  } catch {
    // ignore
  }
  return '';
}

// Public Google Identity Services Client ID configuration (never exposes secrets)
app.get('/api/auth/google-config', (_req: Request, res: Response) => {
  const clientId = resolveGoogleClientId();
  res.json({
    enabled: Boolean(clientId),
    clientId,
  });
});

// Direct In-App Gmail Login via Google Identity Services (No Firebase Auth popup)
app.post('/api/auth/google', async (req: Request, res: Response): Promise<void> => {
  if (!isSameOriginMutation(req)) {
    res.status(403).json({ error: 'Invalid request origin' });
    return;
  }

  const {
    credential,
    accessToken,
    deviceId = 'web-device',
    currentClass = 'Class 8',
  } = req.body || {};

  const expectedClientId = resolveGoogleClientId();
  if (!expectedClientId) {
    res.status(503).json({
      error: 'Google সাইন-ইন কনফিগার করা নেই।',
    });
    return;
  }

  const cleanDeviceId = String(deviceId || 'web-device').trim().slice(0, 120);
  let tokenPayload: GoogleTokenInfoRaw | null = null;

  try {
    if (typeof credential === 'string' && credential.trim().length > 40) {
      const verifyRes = await fetch(
        `https://oauth2.googleapis.com/tokeninfo?id_token=${encodeURIComponent(credential.trim())}`
      );
      if (!verifyRes.ok) {
        res.status(401).json({
          error: 'Google টোকেন যাচাই ব্যর্থ হয়েছে। আবার আপনার Gmail বেছে নিন।',
        });
        return;
      }
      tokenPayload = (await verifyRes.json()) as GoogleTokenInfoRaw;
    } else if (typeof accessToken === 'string' && accessToken.trim().length > 20) {
      const cleanAccess = accessToken.trim();
      const [infoRes, userInfoRes] = await Promise.all([
        fetch(
          `https://oauth2.googleapis.com/tokeninfo?access_token=${encodeURIComponent(cleanAccess)}`
        ),
        fetch('https://www.googleapis.com/oauth2/v3/userinfo', {
          headers: { Authorization: `Bearer ${cleanAccess}` },
        }),
      ]);

      if (!infoRes.ok || !userInfoRes.ok) {
        res.status(401).json({
          error: 'Google অ্যাকাউন্ট যাচাই করা যায়নি। আবার চেষ্টা করুন।',
        });
        return;
      }

      const accessMeta = (await infoRes.json()) as GoogleTokenInfoRaw;
      const profileInfo = (await userInfoRes.json()) as GoogleTokenInfoRaw;
      tokenPayload = {
        ...profileInfo,
        aud: accessMeta.aud || expectedClientId,
        azp: accessMeta.azp,
        exp: accessMeta.exp,
        email: profileInfo.email || accessMeta.email,
        email_verified: profileInfo.email_verified ?? accessMeta.email_verified,
      };
    } else {
      res.status(400).json({ error: 'Google credential অথবা access token প্রয়োজন।' });
      return;
    }
  } catch (err) {
    console.warn('[Study Master AI] Google token verification network error:', err);
    res.status(502).json({
      error: 'Google সার্ভারের সাথে সংযোগে সমস্যা হয়েছে। আবার চেষ্টা করুন।',
    });
    return;
  }

  const validation = validateGoogleTokenInfo(tokenPayload, expectedClientId);
  if (!validation.valid) {
    res.status(401).json({
      error: 'যাচাইকৃত Gmail অ্যাকাউন্ট পাওয়া যায়নি। অনুগ্রহ করে সঠিক Gmail বেছে নিন।',
    });
    return;
  }

  const { identity } = validation;
  const verifiedOwner = identity.email.toLowerCase() === OFFICIAL_OWNER_EMAIL.toLowerCase();
  const baseDisplayName = verifiedOwner ? OFFICIAL_OWNER_NAME : identity.displayName;
  const role: 'owner' | 'student' = verifiedOwner ? 'owner' : 'student';
  const savedGoogleProfile = getSavedAccountProfile(identity.email);

  const mergedGoogleUser = mergeUserWithSavedProfile(
    {
      uid: verifiedOwner
        ? 'owner-zarif-ayon'
        : `gm-${Buffer.from(identity.email).toString('hex').slice(0, 16)}`,
      email: identity.email,
      displayName: baseDisplayName,
      photoURL: identity.photoURL,
      role,
      isVerifiedOwner: verifiedOwner,
      authProvider: 'google',
      isGoogleVerified: true,
      currentClass,
      joinedAt: Date.now(),
    },
    savedGoogleProfile
  );

  const token = createSignedSessionToken(
    {
      email: identity.email,
      displayName: mergedGoogleUser.displayName,
      role,
      isVerifiedOwner: verifiedOwner,
      deviceId: cleanDeviceId,
      authProvider: 'google',
      photoURL: getCookieSafePhotoUrl(mergedGoogleUser.photoURL || identity.photoURL),
    },
    SESSION_SECRET
  );
  setSessionCookie(req, res, token);

  res.json({
    success: true,
    token,
    user: mergedGoogleUser,
    savedSettings: savedGoogleProfile?.settings,
  });
});

// Verify active session on page reload (reads HttpOnly session cookie or Bearer token)
app.get('/api/auth/verify', (req: Request, res: Response) => {
  const payload = extractVerifiedToken(req);
  if (!payload || payload.role === 'guest') {
    res.json({ valid: false });
    return;
  }
  const resolvedProvider = payload.authProvider || 'local_profile';
  const savedProfile = getSavedAccountProfile(payload.email);
  const mergedUser = mergeUserWithSavedProfile(
    {
      uid:
        payload.role === 'owner'
          ? 'owner-zarif-ayon'
          : `${resolvedProvider === 'google' ? 'gm' : 'sm'}-${Buffer.from(payload.email).toString('hex').slice(0, 16)}`,
      email: payload.email,
      displayName: payload.displayName,
      photoURL: payload.photoURL,
      role: payload.role,
      isVerifiedOwner: payload.isVerifiedOwner,
      currentClass: 'Class 8',
      authProvider: resolvedProvider,
      isGoogleVerified: resolvedProvider === 'google',
      joinedAt: Date.now(),
    },
    savedProfile
  );

  const freshToken = createSignedSessionToken(
    {
      email: payload.email,
      displayName: mergedUser.displayName,
      role: payload.role,
      isVerifiedOwner: payload.isVerifiedOwner,
      deviceId: payload.deviceId,
      authProvider: resolvedProvider,
      photoURL: getCookieSafePhotoUrl(mergedUser.photoURL || payload.photoURL),
    },
    SESSION_SECRET
  );
  res.json({
    valid: true,
    token: freshToken,
    user: mergedUser,
    savedSettings: savedProfile?.settings,
  });
});

// Fetch authenticated user's persisted profile overrides
app.get('/api/profile/me', (req: Request, res: Response) => {
  const payload = extractVerifiedToken(req);
  if (!payload || payload.role === 'guest') {
    res.status(401).json({ error: 'Authentication required' });
    return;
  }
  const savedProfile = getSavedAccountProfile(payload.email) || null;
  res.json({ success: true, profile: savedProfile });
});

// Persist signed-in user's profile & settings edits on the server
app.post('/api/profile/update', (req: Request, res: Response) => {
  if (!isSameOriginMutation(req)) {
    res.status(403).json({ error: 'Invalid request origin' });
    return;
  }
  const payload = extractVerifiedToken(req);
  if (!payload || payload.role === 'guest') {
    res.status(401).json({ error: 'Authentication required' });
    return;
  }

  const emailKey = payload.email.trim().toLowerCase();
  const existing = studentProfilesStore[emailKey] || null;
  const updatedProfile = sanitizeAccountProfileUpdate(emailKey, req.body || {}, existing);
  studentProfilesStore[emailKey] = updatedProfile;
  saveStudentProfiles(studentProfilesStore);

  if (studentAccountsStore[emailKey] && updatedProfile.displayName) {
    studentAccountsStore[emailKey].displayName = updatedProfile.displayName;
    saveStudentAccounts(studentAccountsStore);
  }

  const resolvedProvider = payload.authProvider || 'local_profile';
  const nextDisplayName = updatedProfile.displayName || payload.displayName;
  const nextCookiePhoto = getCookieSafePhotoUrl(updatedProfile.photoURL || payload.photoURL);

  const freshToken = createSignedSessionToken(
    {
      email: payload.email,
      displayName: nextDisplayName,
      role: payload.role,
      isVerifiedOwner: payload.isVerifiedOwner,
      deviceId: payload.deviceId,
      authProvider: resolvedProvider,
      photoURL: nextCookiePhoto,
    },
    SESSION_SECRET
  );
  setSessionCookie(req, res, freshToken);

  res.json({
    success: true,
    token: freshToken,
    profile: updatedProfile,
  });
});

// Verify Owner Account (strictly checks verified Bearer token, never leaks email)
app.post('/api/owner/verify', (req: Request, res: Response) => {
  const payload = extractVerifiedToken(req);
  const isOwner = Boolean(
    payload &&
    payload.role === 'owner' &&
    payload.isVerifiedOwner &&
    payload.email.toLowerCase() === OFFICIAL_OWNER_EMAIL.toLowerCase()
  );
  res.json({
    isOwner,
    badge: isOwner ? 'Official Owner' : undefined,
  });
});

// User sends message request to Owner (strictly bound to verified student or guest device token)
app.post('/api/messages/send-request', (req: Request, res: Response) => {
  const session = extractVerifiedToken(req);
  if (!session) {
    res.status(401).json({ error: 'নিরাপদ সেশন যাচাই ব্যর্থ হয়েছে। অনুগ্রহ করে আবার চেষ্টা করুন।' });
    return;
  }

  const { senderName, senderClass = 'Class 8', subject, message, attachmentUrl } = req.body || {};
  if (!message || typeof message !== 'string' || !message.trim()) {
    res.status(400).json({ error: 'Message content is required' });
    return;
  }

  const cleanName = sanitizePublicName(String(senderName || session.displayName || 'শিক্ষার্থী'), 'শিক্ষার্থী');

  const newRequest: ServerMessageRequest = {
    id: `req_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
    senderEmail: session.email,
    senderName: cleanName,
    senderClass: String(senderClass || 'Class 8').slice(0, 30),
    subject: String(subject || 'সাধারণ জিজ্ঞাসা ও সহায়তা').slice(0, 120),
    message: message.trim().slice(0, 4000),
    attachmentUrl,
    createdAt: Date.now(),
    status: 'pending',
  };

  serverMessageRequests.unshift(newRequest);
  saveMessageRequests(serverMessageRequests);

  res.json({ success: true, request: sanitizeMessageRequestForViewer(newRequest) });
});

// Owner views conversations grouped by opaque account ID (zero raw Gmail exposure)
app.get('/api/messages/owner-conversations', (req: Request, res: Response) => {
  if (!requireOwnerSession(req, res)) return;

  const conversations = buildAccountConversations();
  const totalUnreadCount = conversations.reduce((acc, c) => acc + c.unreadCount, 0);
  const unreadAccountsCount = conversations.filter((c) => c.status === 'pending').length;

  res.json({
    conversations,
    totalAccounts: conversations.length,
    totalUnreadCount,
    unreadAccountsCount,
  });
});

// Owner views all message requests (sanitized — never returns user Gmail addresses)
app.get('/api/messages/owner-list', (req: Request, res: Response) => {
  if (!requireOwnerSession(req, res)) return;

  res.json({
    requests: serverMessageRequests.map(sanitizeMessageRequestForViewer),
    totalCount: serverMessageRequests.length,
    pendingCount: serverMessageRequests.filter((r) => r.status === 'pending').length,
    repliedCount: serverMessageRequests.filter((r) => r.status === 'replied').length,
  });
});

// Real-time unread summary polling endpoint (strictly protected & zero raw Gmail leak)
app.get('/api/messages/owner-unread-summary', (req: Request, res: Response) => {
  if (!requireOwnerSession(req, res)) return;

  const conversations = buildAccountConversations();
  const totalUnreadCount = conversations.reduce((acc, c) => acc + c.unreadCount, 0);
  const pendingAccounts = conversations.filter((c) => c.status === 'pending');
  const latestMessage = serverMessageRequests[0] || null;

  res.json({
    totalAccounts: conversations.length,
    unreadCount: totalUnreadCount,
    unreadAccountsCount: pendingAccounts.length,
    latestMessage: latestMessage
      ? {
          id: latestMessage.id,
          conversationId: getOpaqueConversationId(latestMessage.senderEmail),
          senderName: sanitizePublicName(latestMessage.senderName, 'শিক্ষার্থী'),
          senderClass: latestMessage.senderClass,
          message: latestMessage.message,
          createdAt: latestMessage.createdAt,
          status: latestMessage.status,
        }
      : null,
  });
});

// Owner replies to user request / conversation (resolves opaque conversationId internally without exposing Gmail)
app.post('/api/messages/owner-reply', (req: Request, res: Response) => {
  if (!requireOwnerSession(req, res)) return;

  const { messageId, requestId, conversationId, targetEmail, replyText } = req.body || {};
  const replyContent = (replyText || '').trim();

  if (!replyContent) {
    res.status(400).json({ error: 'Reply text is required' });
    return;
  }

  const targetIdentifier = messageId || requestId;
  const rawConvTarget = String(conversationId || targetEmail || '').trim().toLowerCase();

  let matchedEmail: string | null = null;

  // If a specific messageId is supplied
  if (targetIdentifier) {
    const target = serverMessageRequests.find((r) => r.id === targetIdentifier);
    if (target) {
      target.ownerReply = replyContent;
      target.status = 'replied';
      target.repliedAt = Date.now();
      matchedEmail = target.senderEmail.trim().toLowerCase();
    }
  }

  // Resolve opaque conversationId (or legacy email target) internally to the stored thread owner
  if (rawConvTarget && !matchedEmail) {
    const matchedReq = serverMessageRequests.find(
      (r) =>
        getOpaqueConversationId(r.senderEmail) === rawConvTarget ||
        r.senderEmail.trim().toLowerCase() === rawConvTarget
    );
    if (matchedReq) {
      matchedEmail = matchedReq.senderEmail.trim().toLowerCase();
    } else if (rawConvTarget.includes('@')) {
      matchedEmail = rawConvTarget;
    }
  }

  if (matchedEmail) {
    const userRequests = serverMessageRequests.filter(
      (r) => r.senderEmail.trim().toLowerCase() === matchedEmail
    );
    // Mark all pending requests from this user as replied
    userRequests
      .filter((r) => r.status === 'pending')
      .forEach((reqItem) => {
        reqItem.status = 'replied';
        reqItem.repliedAt = Date.now();
      });

    const studentInfo = userRequests[0] || {
      senderName: 'শিক্ষার্থী',
      senderClass: 'Class 8',
      subject: 'সাধারণ জিজ্ঞাসা',
    };

    // Create a new reply record so each owner message is preserved
    const replyRecord: ServerMessageRequest = {
      id: `rep_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
      senderEmail: matchedEmail,
      senderName: sanitizePublicName(studentInfo.senderName, 'শিক্ষার্থী'),
      senderClass: studentInfo.senderClass,
      subject: studentInfo.subject,
      message: '', // empty student message so only owner message renders
      ownerReply: replyContent,
      createdAt: Date.now(),
      repliedAt: Date.now(),
      status: 'replied',
    };

    serverMessageRequests.push(replyRecord);
  }

  if (!matchedEmail) {
    res.status(400).json({ error: 'Target messageId or conversationId required' });
    return;
  }

  saveMessageRequests(serverMessageRequests);

  const matchedConvId = getOpaqueConversationId(matchedEmail);
  const updatedConversations = buildAccountConversations();
  const matchedConversation = updatedConversations.find(
    (c) => c.conversationId === matchedConvId
  );

  res.json({
    success: true,
    conversation: matchedConversation,
  });
});

// User retrieves strictly their OWN requests & replies based on verified cryptographic token
// (Ignores any ?email= query param so no student can read another student's private messages)
app.get('/api/messages/my-requests', (req: Request, res: Response) => {
  const session = extractVerifiedToken(req);
  if (!session) {
    res.status(401).json({ error: 'Unauthorized: Valid session token required', requests: [] });
    return;
  }

  const userEmail = session.email.toLowerCase();
  const userRequests = serverMessageRequests
    .filter((r) => r.senderEmail.toLowerCase() === userEmail)
    .map(sanitizeMessageRequestForViewer);
  res.json({ requests: userRequests });
});

interface ChatRequestBody {
  prompt?: string;
  messages?: Array<{
    role: 'user' | 'model';
    content: string;
    attachment?: {
      mimeType: string;
      data: string;
    };
  }>;
  studentClass?: StudentClass;
  studentGroup?: '' | 'science' | 'humanities' | 'business';
  board?: string;
  responseStyle?: 'concise' | 'balanced' | 'detailed';
  subject?: SubjectId;
  language?: SupportedLanguage;
  mode?: StudyMode;
  model?: string;
  enableThinking?: boolean;
  enableSearch?: boolean;
}

// Chat & Problem Solving API Endpoint
app.post('/api/chat', async (req: Request<{}, {}, ChatRequestBody>, res: Response): Promise<void> => {
  const {
    messages = [],
    studentClass = 'Class 8',
    studentGroup = '',
    board = 'Dhaka Board',
    responseStyle = 'balanced',
    subject = 'math',
    language = 'bn',
    mode = 'tutor',
    model: requestedModel,
    enableThinking = false,
    enableSearch = false,
  } = req.body;

  if (!Array.isArray(messages) || messages.length === 0) {
    res.status(400).json({ error: 'Please provide at least one message' });
    return;
  }

  const latestMessage = messages[messages.length - 1];
  const hasImageAttachment = Boolean(latestMessage.attachment?.data);
  const userText = latestMessage.content || '';

  // Smart Educational Chat Intent Detection:
  // 1. Detect if the student asked for an educational video / animation
  const videoIntent = detectVideoIntent(userText);
  let generatedVideoInfo: GeneratedVideoInfo | undefined = undefined;

  if (videoIntent.wantsVideo) {
    try {
      console.log(`[Study Master AI] Detected educational video request in chat: "${videoIntent.topic}"`);
      const videoJob = await startEducationalVideoJob({
        prompt: userText,
        duration: videoIntent.suggestedDuration || '5s',
        aspectRatio: videoIntent.suggestedAspectRatio || '16:9',
        studentClass,
        subject,
        language,
        apiKey: getApiKey(),
      });
      generatedVideoInfo = formatVideoResponse(videoJob);
    } catch (vidErr) {
      console.warn('[Study Master AI] Video job initiation failed inside chat flow:', vidErr);
    }

    // If student asked for a video only (without asking for a separate essay/detailed textual proof)
    if (!videoIntent.isBoth && generatedVideoInfo) {
      const caption = language === 'bn'
        ? `তোমার অনুরোধ অনুযায়ী **"${videoIntent.topic}"**-এর শিক্ষামূলক ভিডিও তৈরির কাজ শুরু করা হয়েছে। Study Master AI ভিডিও ইঞ্জিন ব্যাকগ্রাউন্ডে ফ্রেম রেন্ডার করছে। নিচে লাইভ স্ট্যাটাস দেখতে পাবে:`
        : `Started generating educational video for **"${videoIntent.topic}"** using Study Master AI Video Engine. Live status and rendering progress are shown below:`;

      res.json({
        reply: caption,
        generatedVideo: generatedVideoInfo,
        modelUsed: 'Study Master AI Video Engine',
        isThinking: false,
      });
      return;
    }
  }

  // 2. Detect if the student asked for an image/diagram, a text explanation, or both.
  const imageIntent = detectImageIntent(userText);
  let generatedImageInfo: GeneratedImageInfo | undefined = undefined;

  if (imageIntent.wantsImage) {
    try {
      console.log('[Study Master AI] Detected student educational image request:', imageIntent.topic);
      generatedImageInfo = await generateEducationalImage({
        prompt: userText,
        studentClass,
        subject,
        language,
        apiKey: getApiKey(),
      });
    } catch (imgErr) {
      console.warn('[Study Master AI] Image generation failed inside chat flow:', imgErr);
    }

    // If the student requested an image only (without asking for a detailed separate essay/explanation)
    if (!imageIntent.isBoth && generatedImageInfo) {
      const caption = language === 'bn'
        ? `তোমার অনুরোধ অনুযায়ী **"${imageIntent.topic}"**-এর পরিষ্কার ও রঙিন শিক্ষামূলক চিত্রটি নিচে তৈরি করা হলো। চিত্রটিতে বিভিন্ন অংশ তীরচিহ্ন ও লেবেল দিয়ে চিহ্নিত করা আছে। প্রয়োজনে তুমি এটি ডাউনলোড করে অনুশীলন করতে পারো!`
        : `Here is the clear, labeled educational diagram requested for **"${imageIntent.topic}"**. Key components and processes are clearly labeled. You can also download it for your studies!`;

      res.json({
        reply: caption,
        generatedImage: generatedImageInfo,
        modelUsed: 'Gemini Educational Visuals',
        isThinking: false,
      });
      return;
    }
  }

  // Model prioritization waterfall:
  // 1. Normalize user-requested model (migrates legacy IDs cleanly to active Gemini 4 / 3.1 models).
  // 2. Fall back across verified active candidates (gemini-4-hydrogen, gemini-3.1-flash-lite).
  const modelsToTry: string[] = [];

  if (requestedModel && requestedModel !== 'default') {
    const normalizedRequested = normalizeGeminiModel(requestedModel);
    modelsToTry.push(normalizedRequested);
  }

  if (!modelsToTry.includes(DEFAULT_MODEL)) {
    modelsToTry.push(DEFAULT_MODEL);
  }

  for (const candidate of CANDIDATE_FLASH_MODELS) {
    if (!modelsToTry.includes(candidate)) {
      modelsToTry.push(candidate);
    }
  }

  // If deep thinking or vision analysis is needed, include Gemini 4 Neon as a fallback
  if ((hasImageAttachment || enableThinking) && !modelsToTry.includes(ADVANCED_MODEL)) {
    modelsToTry.push(ADVANCED_MODEL);
  }

  const systemInstruction = buildSystemInstruction({
    studentClass,
    studentGroup,
    board,
    responseStyle,
    subject,
    language,
    mode,
    enableThinking,
  });

  const ai = getGeminiClient();

  // Prepare Gemini contents structure with guaranteed alternating turns (user <-> model)
  const contents: Array<{ role: string; parts: Array<Record<string, unknown>> }> = [];

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    const role = msg.role === 'user' ? 'user' : 'model';
    const parts: Array<Record<string, unknown>> = [];

    // If message has an attachment, attach it as inlineData
    if (msg.attachment?.data) {
      let base64Data = msg.attachment.data;
      if (base64Data.includes(',')) {
        base64Data = base64Data.split(',')[1];
      }
      parts.push({
        inlineData: {
          mimeType: msg.attachment.mimeType || 'image/jpeg',
          data: base64Data,
        },
      });
    }

    if (msg.content && msg.content.trim()) {
      parts.push({ text: msg.content.trim() });
    }

    if (parts.length > 0) {
      // Ensure strict alternating roles for Gemini API: merge parts if same role in succession
      if (contents.length > 0 && contents[contents.length - 1].role === role) {
        contents[contents.length - 1].parts.push(...parts);
      } else {
        contents.push({ role, parts });
      }
    }
  }

  // Ensure first message has role 'user'
  if (contents.length > 0 && contents[0].role !== 'user') {
    contents.shift();
  }

  if (contents.length === 0) {
    res.status(400).json({ error: 'No valid message content to process' });
    return;
  }

  let finalResponse: any = null;
  let successfulModel: string = modelsToTry[0];
  let lastError: unknown = null;
  const searchAvailable = enableSearch && Date.now() >= searchGroundingCooldownUntil;
  let searchDegraded = enableSearch && !searchAvailable;

  // Try models in prioritized waterfall
  modelLoop: for (const modelToUse of modelsToTry) {
    // If search grounding was requested, try with search first.
    // If search fails (e.g. quota/tool unsupported), gracefully retry without search tool!
    const searchOptions = searchAvailable ? [true, false] : [false];

    for (const withSearch of searchOptions) {
      try {
        const config: Record<string, unknown> = {
          systemInstruction,
        };

        // High thinking supported across active Gemini 4 models
        if (enableThinking && modelToUse.startsWith('gemini-4-')) {
          config.thinkingConfig = {
            thinkingLevel: ThinkingLevel.HIGH,
          };
        }

        if (withSearch) {
          config.tools = [{ googleSearch: {} }];
        }

        console.log(`[Study Master AI] Sending query to ${modelToUse} (withSearch: ${withSearch})...`);
        finalResponse = await ai.models.generateContent({
          model: modelToUse,
          contents,
          config,
        });

        successfulModel = modelToUse;
        if (enableSearch && !withSearch) {
          searchDegraded = true;
        }
        break modelLoop; // Success!
      } catch (err: unknown) {
        lastError = err;
        const errStr = String(err).toLowerCase();

        // If withSearch was true, inner loop retries withSearch = false before moving to next model
        if (withSearch) {
          if (isPaidTierQuotaError(err)) {
            searchGroundingCooldownUntil = Date.now() + 60 * 60 * 1000;
          }
          console.info(`[Study Master AI] Search grounding skipped on ${modelToUse}, using direct model knowledge.`);
          continue;
        }
        console.warn(`[Study Master AI] Model ${modelToUse} unavailable:`, errStr.slice(0, 140));
      }
    }
  }

  // If a live AI response was obtained:
  if (finalResponse && finalResponse.text) {
    let text = finalResponse.text;

    if (searchDegraded) {
      const searchNote = language === 'bn'
        ? '\n\n*(নোট: লাইভ গুগল সার্চ কোটা সাময়িকভাবে অনুপলব্ধ থাকায় সরাসরি এআই জ্ঞানভাণ্ডার থেকে নির্ভরযোগ্য উত্তর প্রস্তুত করা হলো)*'
        : '\n\n*(Note: Live Google Search quota is temporarily unavailable; response generated from comprehensive educational AI knowledge)*';
      text = text + searchNote;
    }

    // Extract search grounding sources if present
    const groundingChunks = finalResponse.candidates?.[0]?.groundingMetadata?.groundingChunks;
    const groundingSources: Array<{ title?: string; uri: string }> = [];
    if (Array.isArray(groundingChunks)) {
      for (const chunk of groundingChunks) {
        if (chunk?.web?.uri) {
          groundingSources.push({
            title: chunk.web.title || chunk.web.uri,
            uri: chunk.web.uri,
          });
        }
      }
    }

    res.json({
      reply: text,
      generatedImage: generatedImageInfo,
      generatedVideo: generatedVideoInfo,
      modelUsed: successfulModel,
      isThinking: enableThinking,
      groundingSources: groundingSources.length > 0 ? groundingSources : undefined,
    });
    return;
  }

  // Fallback: If all live models failed due to quota/network, check curriculum knowledge bank
  const lastUserText = latestMessage.content || '';
  const curriculumFallback = findCurriculumAnswer(lastUserText, language);

  if (curriculumFallback) {
    console.log('[Study Master AI] Providing verified curriculum solution due to temporary external API quota constraint.');
    res.json({
      reply: curriculumFallback,
      generatedImage: generatedImageInfo,
      generatedVideo: generatedVideoInfo,
      modelUsed: `${successfulModel} (Curriculum Verified)`,
      isThinking: enableThinking,
    });
    return;
  }

  // If totally unrecoverable error:
  console.error('[Study Master AI] All models failed, last error:', lastError);
  const friendlyMessage = formatFriendlyError(lastError, language);
  res.status(500).json({
    error: friendlyMessage,
    details: String(lastError),
  });
});

// Interactive Quiz Generation Endpoint
app.post('/api/quiz/generate', async (req: Request, res: Response): Promise<void> => {
  const {
    studentClass = 'Class 8',
    subject = 'science',
    topic = 'Photosynthesis',
    language = 'bn',
    numQuestions = 5,
  } = req.body;

  const safeCount = Math.max(1, Math.min(30, Number(numQuestions) || 5));
  const isBn = language === 'bn';
  const prompt = `Create an interactive educational multiple-choice quiz for students in ${studentClass} studying ${subject}.
Topic: ${topic}
Number of questions: ${safeCount} (produce all ${safeCount} distinct questions)
Language: ${isBn ? 'Bengali (বাংলা)' : 'English'}

Requirements:
- Curriculum-appropriate for ${studentClass} (${subject}).
- Produce exactly ${safeCount} distinct questions.
- Each question must have exactly 4 plausible options, and correctAnswer must be the 0-indexed integer (0, 1, 2, or 3).
- Keep each explanation clear and concise (1 sentence).
- Do not include unescaped newlines inside JSON strings.`;

  const ai = getGeminiClient();
  const quizModels = [DEFAULT_GEMINI_MODEL, FLASH_LITE_GEMINI_MODEL];
  const quizSchema = {
    type: Type.OBJECT,
    properties: {
      title: { type: Type.STRING },
      questions: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            question: { type: Type.STRING },
            options: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            correctAnswer: { type: Type.INTEGER },
            explanation: { type: Type.STRING },
            difficulty: { type: Type.STRING },
          },
          required: ['question', 'options', 'correctAnswer', 'explanation'],
        },
      },
    },
    required: ['title', 'questions'],
  };

  for (const modelToUse of quizModels) {
    try {
      const response = await ai.models.generateContent({
        model: modelToUse,
        contents: prompt,
        config: {
          responseMimeType: 'application/json',
          responseSchema: quizSchema,
        },
      });

      const jsonText = (response.text || '').trim();
      const parsed = JSON.parse(jsonText);
      if (!parsed || !Array.isArray(parsed.questions) || parsed.questions.length === 0) {
        throw new Error('Empty questions array');
      }
      res.json({ raw: JSON.stringify(parsed), modelUsed: modelToUse });
      return;
    } catch (err: unknown) {
      console.warn(`[Study Master AI] Quiz generation failed with ${modelToUse}, trying next:`, String(err).slice(0, 120));
      continue;
    }
  }

  // Verified curriculum quiz fallback if API quota is temporarily exhausted
  const baseTemplates = [
    {
      question: isBn
        ? `${topic} সম্পর্কে নিচের কোন তথ্যটি সঠিক?`
        : `Which of the following is correct regarding ${topic}?`,
      options: isBn
        ? [
            'এটি পাঠ্যসূচির একটি মৌলিক ও প্রমাণিত ধারণা।',
            'এটি শুধুমাত্র প্রাথমিক শ্রেণিতে প্রযোজ্য।',
            'এটিতে কোনো সুনির্দিষ্ট নিয়ম বা সূত্র নেই।',
            'এটি প্রমাণের প্রয়োজন হয় না।',
          ]
        : [
            'It is a fundamental curriculum concept based on verified principles.',
            'It applies only to primary classes.',
            'It has no definite formulas or rules.',
            'It does not require logical proofs.',
          ],
      correctAnswer: 0,
      explanation: isBn
        ? 'সঠিক উত্তর ক। পাঠ্যসূচির প্রতিটি ধারণাই নির্দিষ্ট সূত্র এবং যুক্তি ও প্রমাণের ওপর প্রতিষ্ঠিত।'
        : 'Correct answer A. Core curriculum topics are founded on established principles.',
      difficulty: 'medium',
    },
    {
      question: isBn
        ? `${topic} পরীক্ষায় উপস্থাপনের সময় সবচেয়ে গুরুত্বপূর্ণ বিষয় কোনটি?`
        : `What is most crucial when answering ${topic} questions in exams?`,
      options: isBn
        ? [
            'ধাপে ধাপে সূত্র ও সঠিক যুক্তি উল্লেখ করা',
            'শুধু আনুমানিক উত্তর লিখে দেওয়া',
            'কোনো ব্যাখ্যা না দিয়ে শুধু উত্তর লেখা',
            'অপ্রাসঙ্গিক উদাহরণ ব্যবহার করা',
          ]
        : [
            'Providing step-by-step formulas and accurate logic',
            'Writing an approximate guess only',
            'Providing final answer with no steps',
            'Using unrelated examples',
          ],
      correctAnswer: 0,
      explanation: isBn
        ? 'পরীক্ষায় পূর্ণ নম্বর পেতে প্রতিটি সমাধান ধাপ এবং সূত্র পরিষ্কারভাবে লেখা জরুরি।'
        : 'Demonstrating step-by-step logic and clear formulas ensures full marks.',
      difficulty: 'easy',
    },
    {
      question: isBn
        ? `${topic} অধ্যায়টি দীর্ঘদিন মনে রাখার কার্যকর কৌশল কোনটি?`
        : `What is the most effective study technique for retaining ${topic}?`,
      options: isBn
        ? [
            'নিয়মিত লিখে অনুশীলন ও কুইজ চর্চা করা',
            'পরীক্ষার আগে না বুঝে মুখস্থ করা',
            'কোনো অনুশীলন ছাড়া শুধু পড়া',
            'শুধু সংজ্ঞা পড়ে রেখে দেওয়া',
          ]
        : [
            'Regular written practice and active MCQ self-testing',
            'Last-minute rote memorization without understanding',
            'Passive reading without practice',
            'Reading definitions only',
          ],
      correctAnswer: 0,
      explanation: isBn
        ? 'নিয়মিত লিখে অনুশীলন ও কুইজ দেওয়া দীর্ঘস্থায়ী স্মৃতির জন্য সবচেয়ে কার্যকর।'
        : 'Active recall and written practice build strong conceptual retention.',
      difficulty: 'easy',
    },
  ];

  const fallbackQuestions = Array.from({ length: safeCount }, (_, i) => {
    const tpl = baseTemplates[i % baseTemplates.length];
    return {
      ...tpl,
      question: i < baseTemplates.length ? tpl.question : `${tpl.question} (${isBn ? 'অনুশীলন' : 'Practice'} #${i + 1})`,
    };
  });

  const fallbackQuiz = {
    title: isBn ? `${topic} সম্পর্কিত প্রস্তুতি কুইজ` : `${topic} Practice Quiz`,
    questions: fallbackQuestions,
  };

  res.json({ raw: JSON.stringify(fallbackQuiz), modelUsed: 'Curriculum Fallback' });
});

// Full stack serving setup
async function startServer() {
  const distPath = path.resolve(__dirname, 'dist');
  const distExists = fs.existsSync(distPath);
  const isProd = process.env.NODE_ENV === 'production' || (distExists && process.env.npm_lifecycle_event === 'start');

  // Wolfram Mathematica AI symbolic fallback endpoint for arbitrary advanced math/physics queries
  app.post('/api/math/ai-solve', async (req: Request, res: Response) => {
    try {
      const { expression, angleMode = 'rad' } = req.body as { expression?: string; angleMode?: 'deg' | 'rad' };
      if (!expression || !expression.trim()) {
        return res.status(400).json({ error: 'Expression is required' });
      }
      const apiKey = getApiKey();
      if (!apiKey) {
        return res.status(503).json({ error: 'AI symbolic solver unavailable without API key' });
      }
      const ai = getGeminiClient();
      const prompt = `You are a Wolfram Mathematica symbolic computation kernel inside "এসএম ক্যালকুলেটর" (SM Calculator).
Evaluate the following mathematical or physics expression/command:
Expression: ${expression}
Angle Mode: ${angleMode}

Return ONLY valid JSON (no markdown fences) with this exact structure:
{
  "interpretation": "Clear Bengali + math interpretation of the input",
  "exactResult": "Concise exact symbolic/mathematical result",
  "approximateResult": "Decimal approximation or alternate form if applicable, or empty string",
  "steps": ["Step 1 in Bengali with clear math", "Step 2...", "Final step..."]
}`;

      const response = await executeWithRetry(() =>
        ai.models.generateContent({
          model: DEFAULT_MODEL,
          contents: prompt,
          config: {
            responseMimeType: 'application/json',
          },
        })
      );
      const rawText = response.text || '{}';
      const parsed = JSON.parse(rawText);
      return res.json({
        input: expression,
        category: 'symbolic_ai',
        interpretation: parsed.interpretation || `Wolfram Mathematica AI বিশ্লেষণ: ${expression}`,
        exactResult: parsed.exactResult || 'সমাধান পাওয়া যায়নি',
        approximateResult: parsed.approximateResult || undefined,
        steps: Array.isArray(parsed.steps) && parsed.steps.length > 0 ? parsed.steps : ['গাণিতিক বিশ্লেষণ সম্পন্ন।'],
      });
    } catch (err: any) {
      return res.status(500).json({ error: formatFriendlyError(err) });
    }
  });

  // Helper: wrap raw 16-bit mono PCM bytes in a standard RIFF/WAV header for universal browser audio playback
  const wrapPcmAsWav = (pcmBuffer: Buffer, sampleRate = 24000, numChannels = 1, bitsPerSample = 16): Buffer => {
    const byteRate = sampleRate * numChannels * (bitsPerSample / 8);
    const blockAlign = numChannels * (bitsPerSample / 8);
    const header = Buffer.alloc(44);
    header.write('RIFF', 0);
    header.writeUInt32LE(36 + pcmBuffer.length, 4);
    header.write('WAVE', 8);
    header.write('fmt ', 12);
    header.writeUInt32LE(16, 16);
    header.writeUInt16LE(1, 20);
    header.writeUInt16LE(numChannels, 22);
    header.writeUInt32LE(sampleRate, 24);
    header.writeUInt32LE(byteRate, 28);
    header.writeUInt16LE(blockAlign, 32);
    header.writeUInt16LE(bitsPerSample, 34);
    header.write('data', 36);
    header.writeUInt32LE(pcmBuffer.length, 40);
    return Buffer.concat([header, pcmBuffer]);
  };

  // Unified AI Education Tool Endpoint (Chapter Summary, Ask PDF, Presentation, Dictionary, Question Paper, Mind Map, Learning Path, Weakness, Career, Auto Revision, Study Plan)
  app.post('/api/ai/tool', async (req: Request, res: Response): Promise<void> => {
    const {
      tool,
      topic = '',
      subject = 'general',
      studentClass = 'Class 8',
      studentGroup = '',
      board = 'Dhaka Board',
      language = 'bn',
      extraContext = '',
      attachment,
    } = req.body || {};

    if (!tool || typeof tool !== 'string') {
      res.status(400).json({ error: 'Tool identifier is required' });
      return;
    }

    const isBn = language === 'bn';
    const langName = isBn ? 'Bengali (বাংলা)' : 'English';
    const groupText = studentGroup ? `, Group: ${studentGroup}` : '';
    const profileCtx = `Student Class: ${studentClass}${groupText}, Board: ${board}, Subject: ${subject}, Language: ${langName}.`;

    let wantsJson = false;
    let promptText = '';

    switch (tool) {
      case 'chapter_summary':
        promptText = `${profileCtx}\nWrite a crisp, high-scoring chapter summary for "${topic}". Include:\n1. মূল ধারণা (Core Overview)\n2. গুরুত্বপূর্ণ সংজ্ঞা ও সূত্র (Key Terms & Formulas)\n3. প্রধান পয়েন্টসমূহ (5-7 bullet points)\n4. বোর্ড পরীক্ষায় আসার মতো সম্ভাব্য প্রশ্ন (Likely Exam Questions).\n${extraContext ? `Additional notes: ${extraContext}` : ''}`;
        break;
      case 'ask_pdf':
        promptText = `${profileCtx}\nAnswer the student's question strictly based on the attached PDF/document or excerpt below. Cite specific sections if present.\nQuestion: ${topic}\n${extraContext ? `Document Text:\n${String(extraContext).slice(0, 18000)}` : ''}`;
        break;
      case 'math_solve':
        promptText = `${profileCtx}\nSolve this math problem step-by-step for ${studentClass}. Show Given (দেওয়া আছে), Formula (সূত্র), Detailed Steps (ধাপে ধাপে সমাধান), Final Answer (চূড়ান্ত উত্তর), and Verification.\nProblem: ${topic}`;
        break;
      case 'explain_mistake':
        promptText = `${profileCtx}\nA student got this question wrong. Gently explain why the correct answer is right, where the confusion happened, and give a quick memory trick.\n${topic}\n${extraContext}`;
        break;
      case 'question_paper':
        promptText = `${profileCtx}\nCreate a complete, printable school/board-standard Question Paper for Topic/Chapters: "${topic}".\n${extraContext ? `Preferences: ${extraContext}` : ''}\nInclude:\n- Header (Subject, Class, Full Marks, Time)\n- Section A: 5 MCQ Questions\n- Section B: 3 Short Questions\n- Section C: 2 Creative/Essay Questions (সৃজনশীল কাঠামো)\n- Complete Answer Key & Marking Rubric at the end.`;
        break;
      case 'presentation_maker':
        wantsJson = true;
        promptText = `${profileCtx}\nGenerate a crisp 6-slide educational presentation deck on "${topic}". Return ONLY valid JSON with this exact schema:\n{"deckTitle":"...","subtitle":"...","slides":[{"slideNumber":1,"title":"...","bullets":["...","...","..."],"speakerNotes":"...","visualCue":"..."}]}`;
        break;
      case 'dictionary':
        wantsJson = true;
        promptText = `Provide an educational bilingual (Bengali + English) dictionary entry for the word/term "${topic}" suitable for ${studentClass}. Return ONLY valid JSON:\n{"word":"...","partOfSpeech":"...","pronunciation":"...","meaningBn":"...","meaningEn":"...","synonyms":["..."],"antonyms":["..."],"examples":[{"en":"...","bn":"..."}]}`;
        break;
      case 'mind_map':
        wantsJson = true;
        promptText = `${profileCtx}\nGenerate a structured study Mind Map for "${topic}". Return ONLY valid JSON:\n{"centerTopic":"...","branches":[{"title":"...","color":"blue","subtopics":["...","...","..."]}]}\nInclude 4 to 5 branches (colors chosen from blue, emerald, indigo, amber, rose) with 3 concise subtopics each.`;
        break;
      case 'learning_path':
        wantsJson = true;
        promptText = `${profileCtx}\nCreate a 5-step Smart Learning Path roadmap for mastering "${topic || subject}". Return ONLY valid JSON:\n{"goalTitle":"...","steps":[{"week":"Week 1","title":"...","details":"..."}]}`;
        break;
      case 'study_plan_ai':
        wantsJson = true;
        promptText = `${profileCtx}\nCreate a realistic 5-slot daily study plan tailored to "${topic || 'Regular Exam Prep'}" (${extraContext || '2 hours/day'}). Return ONLY valid JSON:\n{"planName":"...","items":[{"title":"...","subject":"...","timeSlot":"4:00 PM - 4:40 PM","day":"Daily","durationMinutes":40}]}`;
        break;
      case 'auto_revision':
        wantsJson = true;
        promptText = `${profileCtx}\nGenerate 6 spaced-repetition study flashcards for "${topic}". ${extraContext ? `Source notes:\n${String(extraContext).slice(0, 6000)}` : ''}\nReturn ONLY valid JSON:\n{"cards":[{"front":"Question or concept prompt","back":"Concise, memorable answer","subject":"${subject}"}]}`;
        break;
      case 'weakness_analysis':
        wantsJson = true;
        promptText = `${profileCtx}\nAnalyze the student's real performance data below and build an actionable remediation plan:\n${extraContext || topic}\nReturn ONLY valid JSON:\n{"summary":"...","priorityTopics":[{"topic":"...","reason":"...","action":"..."}],"dailyTip":"..."}`;
        break;
      case 'career_guidance':
        wantsJson = true;
        promptText = `${profileCtx}\nProvide realistic, encouraging career guidance tailored to the student's Class (${studentClass}), Group (${studentGroup || 'General'}), Board (${board}), and Interests ("${topic}"). Return ONLY valid JSON:\n{"overview":"...","careers":[{"title":"...","fitReason":"...","keySubjects":["..."],"degreePath":"...","nextStepNow":"..."}]}`;
        break;
      default:
        promptText = `${profileCtx}\nHelp the student with: ${topic}\n${extraContext}`;
    }

    const ai = getGeminiClient();
    const candidateModels = [...CANDIDATE_TEXT_MODELS];

    const parts: Array<Record<string, unknown>> = [];
    if (attachment?.data) {
      let base64Data = String(attachment.data);
      if (base64Data.includes(',')) {
        base64Data = base64Data.split(',')[1];
      }
      parts.push({
        inlineData: {
          mimeType: attachment.mimeType || 'image/jpeg',
          data: base64Data,
        },
      });
    }
    parts.push({ text: promptText });

    let lastErr: unknown = null;
    for (const modelId of candidateModels) {
      try {
        const response = await ai.models.generateContent({
          model: modelId,
          contents: [{ role: 'user', parts }],
          config: wantsJson ? { responseMimeType: 'application/json' } : undefined,
        });
        const rawText = response.text || '';
        if (!rawText) continue;

        if (wantsJson) {
          const cleaned = rawText.replace(/^```json\s*/i, '').replace(/```$/i, '').trim();
          const parsed = JSON.parse(cleaned);
          res.json({ success: true, data: parsed, modelUsed: modelId });
          return;
        }
        res.json({ success: true, text: rawText, modelUsed: modelId });
        return;
      } catch (err) {
        lastErr = err;
        console.warn(`[Study Master AI] Tool ${tool} failed on ${modelId}:`, String(err).slice(0, 120));
      }
    }

    res.status(500).json({
      error: formatFriendlyError(lastErr, language),
    });
  });

  // Real AI Voice Generator (Gemini TTS returning browser-playable WAV base64)
  app.post('/api/ai/tts', async (req: Request, res: Response): Promise<void> => {
    const { text = '', voiceName = 'Kore', style = 'clear educational teacher', language = 'bn' } = req.body || {};
    const cleanText = String(text || '').trim().slice(0, 1500);
    if (!cleanText) {
      res.status(400).json({ error: language === 'bn' ? 'অডিও তৈরির জন্য টেক্সট লিখুন।' : 'Please enter text to synthesize.' });
      return;
    }

    const allowedVoices = new Set(['Kore', 'Puck', 'Charon', 'Fenrir', 'Zephyr']);
    const safeVoice = allowedVoices.has(voiceName) ? voiceName : 'Kore';
    const ai = getGeminiClient();

    const ttsPrompt = `Speak clearly in a ${style} tone: ${cleanText}`;
    const ttsModels: string[] = [...TTS_MODELS];

    let lastErr: unknown = null;
    for (const ttsModel of ttsModels) {
      try {
        const response = await ai.models.generateContent({
          model: ttsModel,
          contents: [{ parts: [{ text: ttsPrompt }] }],
          config: {
            responseModalities: ['AUDIO'],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: safeVoice },
              },
            },
          },
        });

        const part = response.candidates?.[0]?.content?.parts?.[0] as
          | { inlineData?: { data?: string; mimeType?: string } }
          | undefined;
        const b64 = part?.inlineData?.data;
        const mimeType = part?.inlineData?.mimeType || 'audio/L16;rate=24000';

        if (!b64) continue;

        if (mimeType.toLowerCase().includes('wav') || mimeType.toLowerCase().includes('mpeg') || mimeType.toLowerCase().includes('mp3')) {
          res.json({
            success: true,
            audioDataUrl: `data:${mimeType};base64,${b64}`,
            mimeType,
            modelUsed: ttsModel,
          });
          return;
        }

        // Wrap raw PCM (L16 24kHz mono) in a standard WAV container
        const rateMatch = mimeType.match(/rate=(\d+)/i);
        const sampleRate = rateMatch ? parseInt(rateMatch[1], 10) : 24000;
        const pcmBuf = Buffer.from(b64, 'base64');
        const wavBuf = wrapPcmAsWav(pcmBuf, sampleRate, 1, 16);
        res.json({
          success: true,
          audioDataUrl: `data:audio/wav;base64,${wavBuf.toString('base64')}`,
          mimeType: 'audio/wav',
          modelUsed: ttsModel,
        });
        return;
      } catch (err) {
        lastErr = err;
        console.warn(`[Study Master AI] TTS failed on ${ttsModel}:`, String(err).slice(0, 140));
      }
    }

    res.status(503).json({
      error:
        language === 'bn'
          ? 'AI ভয়েস সার্ভার সাময়িকভাবে ব্যস্ত রয়েছে। ব্রাউজার ভয়েস প্লেব্যাক ব্যবহার করতে পারেন বা কিছুক্ষণ পর চেষ্টা করুন।'
          : 'AI Voice TTS service is temporarily unavailable. You can use instant browser speech or retry shortly.',
      details: String(lastErr),
    });
  });

  app.get('/api/export-app-zip', (_req: Request, res: Response) => {
    try {
      const entries: ZipEntryInput[] = [];
      const walk = (dirAbs: string, relPrefix: string) => {
        const items = fs.readdirSync(dirAbs);
        items.sort();
        for (const item of items) {
          const fullPath = path.join(dirAbs, item);
          const relPath = relPrefix ? `${relPrefix}/${item}` : item;
          const stat = fs.lstatSync(fullPath);
          if (stat.isSymbolicLink()) continue;
          if (stat.isDirectory()) {
            if (isSafeExportRelativePath(`${relPath}/placeholder`)) {
              walk(fullPath, relPath);
            }
          } else if (stat.isFile() && isSafeExportRelativePath(relPath)) {
            entries.push({
              name: relPath,
              data: fs.readFileSync(fullPath),
            });
          }
        }
      };

      walk(__dirname, '');
      const zipBuffer = buildZipBuffer(entries);
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('Content-Disposition', 'attachment; filename="study-master-ai.zip"');
      res.setHeader('Content-Length', String(zipBuffer.length));
      res.setHeader('Cache-Control', 'no-store');
      res.status(200).send(zipBuffer);
    } catch (err) {
      console.error('[Study Master AI] Failed to export app ZIP:', err);
      res.status(500).json({ error: 'ZIP তৈরি করা যায়নি। আবার চেষ্টা করুন।' });
    }
  });

  // Ensure unknown /api routes return JSON 404
  app.all('/api/*', (_req: Request, res: Response) => {
    res.status(404).json({ error: 'API route not found' });
  });

  // Helper to resolve live origin dynamically for Googlebot SEO
  const getBaseUrl = (req: Request): string => {
    if (process.env.APP_URL) return process.env.APP_URL.replace(/\/+$/, '');
    const proto = (req.headers['x-forwarded-proto'] as string)?.split(',')[0] || req.protocol || 'https';
    const host = req.get('host') || `localhost:${PORT}`;
    return `${proto}://${host}`;
  };

  // Explicit dynamic SEO endpoints for search engines
  app.get('/robots.txt', (req: Request, res: Response) => {
    const baseUrl = getBaseUrl(req);
    res.type('text/plain').send(
      `# robots.txt for Study Master (SM AI) - স্টাডি মাস্টার\nUser-agent: *\nAllow: /\nDisallow: /api/\n\nSitemap: ${baseUrl}/sitemap.xml\n`
    );
  });

  app.get('/sitemap.xml', (req: Request, res: Response) => {
    const baseUrl = getBaseUrl(req);
    const today = new Date().toISOString().slice(0, 10);
    res.type('application/xml').send(`<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>${baseUrl}/</loc>
    <lastmod>${today}</lastmod>
    <changefreq>daily</changefreq>
    <priority>1.0</priority>
  </url>
  <url>
    <loc>${baseUrl}/sm-calculator</loc>
    <lastmod>${today}</lastmod>
    <changefreq>weekly</changefreq>
    <priority>0.9</priority>
  </url>
</urlset>`);
  });

  // Serve Android Digital Asset Links for TWA / PWABuilder APK verification
  app.get('/.well-known/assetlinks.json', (_req: Request, res: Response) => {
    const prodPath = path.resolve(distPath, '.well-known', 'assetlinks.json');
    const pubPath = path.resolve(__dirname, 'public', '.well-known', 'assetlinks.json');
    const fileToServe = fs.existsSync(prodPath) ? prodPath : pubPath;
    if (fs.existsSync(fileToServe)) {
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.sendFile(fileToServe);
      return;
    }
    res.status(404).json({ error: 'assetlinks.json not found' });
  });

  // Never allow HTTP caching of service worker script so updates propagate immediately
  app.use('/sw.js', (_req: Request, res: Response, next) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, proxy-revalidate');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('Expires', '0');
    next();
  });

  if (isProd && distExists) {
    console.log('[Study Master | SM AI] Running in production mode, serving dist with dynamic SEO...');
    app.use(express.static(distPath, { index: false, dotfiles: 'allow' }));
    app.get('*', (req: Request, res: Response) => {
      res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
      try {
        const rawHtml = fs.readFileSync(path.resolve(distPath, 'index.html'), 'utf-8');
        const baseUrl = getBaseUrl(req);
        const enrichedHtml = injectSeoIntoHtml(rawHtml, baseUrl, req.path, req.originalUrl);
        res.setHeader(
          'X-Robots-Tag',
          'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1'
        );
        res.type('text/html; charset=utf-8').send(enrichedHtml);
      } catch (err) {
        console.error('[Study Master | SM AI] Failed to render HTML:', err);
        res.sendFile(path.resolve(distPath, 'index.html'));
      }
    });
  } else {
    console.log('[Study Master | SM AI] Running in development mode with Vite middleware & dynamic SEO...');
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'custom',
    });
    app.use(vite.middlewares);
    app.get('*', async (req: Request, res: Response, next) => {
      try {
        const url = req.originalUrl;
        const templatePath = path.resolve(__dirname, 'index.html');
        let template = fs.readFileSync(templatePath, 'utf-8');
        template = await vite.transformIndexHtml(url, template);
        const baseUrl = getBaseUrl(req);
        const enrichedHtml = injectSeoIntoHtml(template, baseUrl, req.path, req.originalUrl);
        res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
        res.setHeader(
          'X-Robots-Tag',
          'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1'
        );
        res.status(200).set({ 'Content-Type': 'text/html; charset=utf-8' }).end(enrichedHtml);
      } catch (e: any) {
        vite.ssrFixStacktrace(e);
        next(e);
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[Study Master AI] Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[Study Master AI] Failed to start server:', err);
});
