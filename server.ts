import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type, type Schema } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.use(express.json({ limit: '25mb' }));

// Health check endpoint for uptime & warm-up pings
app.get('/api/health', (_req: Request, res: Response) => {
  res.json({ ok: true, status: 'online', ts: Date.now() });
});

// Initialize Gemini client lazily with required telemetry header
function getAiClient(): GoogleGenAI {
  return new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

interface ImagePartInput {
  mimeType: string;
  data: string;
}

interface GenerateBody {
  classLevel: number;
  subject: string;
  sourceType: 'nctb' | 'passage' | 'images';
  chapter?: string;
  passage?: string;
  images?: ImagePartInput[];
  imageNote?: string;
  guideStyle?: string;
  questionKind: 'mcq' | 'short' | 'creative';
  count: number;
  difficulty: 'easy' | 'medium' | 'hard';
  avoidTopics?: string;
}

function getResponseSchema(kind: 'mcq' | 'short' | 'creative'): Schema {
  if (kind === 'mcq') {
    return {
      type: Type.OBJECT,
      properties: {
        items: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              q: { type: Type.STRING, description: 'Question stem in pure Bangla (or English/math notation if subject requires)' },
              o: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: 'Exactly 4 distinct answer options',
              },
              a: { type: Type.INTEGER, description: '0-based index (0, 1, 2, or 3) of the single correct option' },
              e: { type: Type.STRING, description: 'Concise one-sentence explanation for the correct answer' },
            },
            required: ['q', 'o', 'a', 'e'],
          },
        },
      },
      required: ['items'],
    };
  }

  if (kind === 'short') {
    return {
      type: Type.OBJECT,
      properties: {
        items: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              q: { type: Type.STRING, description: 'Short answer question' },
              a: { type: Type.STRING, description: 'Ideal concise answer' },
              m: { type: Type.INTEGER, description: 'Marks for the question, default 2' },
            },
            required: ['q', 'a', 'm'],
          },
        },
      },
      required: ['items'],
    };
  }

  return {
    type: Type.OBJECT,
    properties: {
      items: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            s: { type: Type.STRING, description: 'Original creative stimulus (উদ্দীপক paragraph or scenario)' },
            p: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  q: { type: Type.STRING, description: 'Sub-question for ক (1), খ (2), গ (3), or ঘ (4)' },
                  a: { type: Type.STRING, description: 'Model answer for this sub-question' },
                  m: { type: Type.INTEGER, description: 'Marks: 1 for ক, 2 for খ, 3 for গ, 4 for ঘ' },
                },
                required: ['q', 'a', 'm'],
              },
            },
          },
          required: ['s', 'p'],
        },
      },
    },
    required: ['items'],
  };
}

function validateGeneratedPayload(kind: 'mcq' | 'short' | 'creative', parsed: unknown): boolean {
  if (!parsed || typeof parsed !== 'object') return false;
  const obj = parsed as { items?: unknown[] };
  if (!Array.isArray(obj.items) || obj.items.length === 0) return false;

  if (kind === 'mcq') {
    return obj.items.every((item) => {
      if (!item || typeof item !== 'object') return false;
      const m = item as { q?: unknown; o?: unknown; a?: unknown; e?: unknown };
      return (
        typeof m.q === 'string' &&
        m.q.trim().length > 0 &&
        Array.isArray(m.o) &&
        m.o.length === 4 &&
        m.o.every((opt) => typeof opt === 'string' && opt.trim().length > 0) &&
        typeof m.a === 'number' &&
        Number.isInteger(m.a) &&
        m.a >= 0 &&
        m.a <= 3 &&
        typeof m.e === 'string' &&
        m.e.trim().length > 0
      );
    });
  }

  if (kind === 'short') {
    return obj.items.every((item) => {
      if (!item || typeof item !== 'object') return false;
      const s = item as { q?: unknown; a?: unknown; m?: unknown };
      return (
        typeof s.q === 'string' &&
        s.q.trim().length > 0 &&
        typeof s.a === 'string' &&
        s.a.trim().length > 0 &&
        typeof s.m === 'number'
      );
    });
  }

  return obj.items.every((item) => {
    if (!item || typeof item !== 'object') return false;
    const c = item as { s?: unknown; p?: unknown[] };
    return (
      typeof c.s === 'string' &&
      c.s.trim().length > 0 &&
      Array.isArray(c.p) &&
      c.p.length === 4 &&
      c.p.every((part) => {
        if (!part || typeof part !== 'object') return false;
        const pt = part as { q?: unknown; a?: unknown; m?: unknown };
        return (
          typeof pt.q === 'string' &&
          pt.q.trim().length > 0 &&
          typeof pt.a === 'string' &&
          pt.a.trim().length > 0 &&
          typeof pt.m === 'number'
        );
      })
    );
  });
}

function buildPrompt(body: GenerateBody): { systemInstruction: string; userPrompt: string } {
  const diffMap: Record<string, string> = {
    easy: 'সহজ (মৌলিক ধারণা ও স্মরণনির্ভর)',
    medium: 'মাঝারি (বোধগম্যতা ও প্রয়োগমূলক)',
    hard: 'কঠিন (বিশ্লেষণ, উচ্চতর দক্ষতা ও সূক্ষ্ম যাচাই)',
  };

  const guideInstruction =
    body.guideStyle && body.guideStyle !== 'none'
      ? `গাইডের ধাঁচ: "${body.guideStyle}"-এর মতো প্রশ্নমান, কাঠামো ও গভীরতা অনুসরণ করো; তবে কোনো গাইডের লেখা হুবহু নকল করবে না, সম্পূর্ণ মৌলিক প্রশ্ন তৈরি করো।`
      : '';

  let sourceInstruction = '';
  if (body.sourceType === 'nctb') {
    sourceInstruction = `উৎস: বাংলাদেশের জাতীয় শিক্ষাক্রম ও পাঠ্যপুস্তক বোর্ড (NCTB)-এর শ্রেণি ${body.classLevel}, বিষয় "${body.subject}"-এর প্রকৃত পাঠ্যসূচি। অধ্যায়/পরিচ্ছেদ: "${body.chapter || 'সম্পূর্ণ পাঠ্যবইয়ের প্রাসঙ্গিক অধ্যায়'}". শুধু প্রকৃত NCTB পাঠ্যসূচির মধ্য থেকেই প্রশ্ন বানাবে।`;
  } else if (body.sourceType === 'passage') {
    sourceInstruction = `উৎস: নিচের প্রদত্ত পাঠ্যাংশ। প্রশ্নগুলো কেবল এই পাঠ্যাংশের তথ্যের ওপর ভিত্তি করেই বানাবে, বাইরের তথ্য আনবে না:\n"""\n${(body.passage || '').slice(0, 12000)}\n"""`;
  } else {
    sourceInstruction = `উৎস: সংযুক্ত ছবিগুলো মনোযোগ দিয়ে পড়ে কেবল সেই পাঠ্যবস্তু থেকে প্রশ্ন তৈরি করো।${
      body.imageNote ? ` শিক্ষকের অতিরিক্ত নোট: ${body.imageNote}` : ''
    }`;
  }

  let formatInstruction = '';
  if (body.questionKind === 'mcq') {
    formatInstruction = `ঠিক ${body.count}টি বহুনির্বাচনি (MCQ) প্রশ্ন তৈরি করো। প্রতিটি প্রশ্নে ঠিক ৪টি অপশন ("o") থাকবে, একটি মাত্র সঠিক উত্তর থাকবে, সঠিক উত্তরের সূচক ("a": 0 থেকে 3) বিভিন্ন প্রশ্নে ভিন্ন ভিন্ন অবস্থানে বণ্টন করবে (সব উত্তর 0 বা একই সূচকে রাখবে না), এবং ১–২ বাক্যে স্পষ্ট ও যুক্তিসহ ব্যাখ্যা ("e") দেবে।`;
  } else if (body.questionKind === 'short') {
    formatInstruction = `ঠিক ${body.count}টি সংক্ষিপ্ত উত্তর প্রশ্ন তৈরি করো। প্রতিটি প্রশ্নের জন্য আদর্শ সংক্ষিপ্ত উত্তর ("a") ও নম্বর ("m": 2) দাও।`;
  } else {
    formatInstruction = `ঠিক ${body.count}টি সৃজনশীল (CQ) প্রশ্ন তৈরি করো। প্রতিটি প্রশ্নে একটি মৌলিক ও বাস্তবসম্মত উদ্দীপক ("s") থাকবে এবং তার নিচে ঠিক ৪টি অংশ ("p") থাকবে: ক-অংশ জ্ঞানমূলক (m: 1), খ-অংশ অনুধাবনমূলক (m: 2), গ-অংশ প্রয়োগমূলক (m: 3), ঘ-অংশ উচ্চতর দক্ষতামূলক (m: 4)। গ ও ঘ অংশ যেন অবশ্যই উদ্দীপকের সাথে যুক্ত থাকে। প্রতিটি অংশের আদর্শ উত্তর ("a") ও নম্বর ("m") দাও।`;
  }

  const isEnglishSubject = /english|ইংরেজি/i.test(body.subject);
  const isMathOrScience = /গণিত|math|পদার্থ|রসায়ন|physics|chemistry/i.test(body.subject);

  let religionRule = '';
  if (/ইসলাম|islam/i.test(body.subject)) {
    religionRule = 'বিষয় ইসলাম শিক্ষা হওয়ায় প্রামাণিক কুরআন-হাদিস, আকাইদ, ইবাদত, আখলাক ও ইসলামের ইতিহাসের সঠিক পরিভাষা ও সম্মানসূচক শব্দ (যেমন: হযরত মুহাম্মদ (সা.)) ব্যবহার করবে।';
  } else if (/হিন্দু|সনাতন|hindu/i.test(body.subject)) {
    religionRule = 'বিষয় হিন্দু ধর্ম ও নৈতিক শিক্ষা হওয়ায় সনাতন ধর্মের প্রামাণিক গ্রন্থ (বেদ, উপনিষদ, শ্রীমদ্ভগবদ্গীতা, রামায়ণ, মহাভারত), পূজা-উপাসনা ও নৈতিক উপাখ্যানের সঠিক পরিভাষা ব্যবহার করবে।';
  } else if (/খ্রিষ্ট|খ্রিস্ট|christian/i.test(body.subject)) {
    religionRule = 'বিষয় খ্রিষ্টধর্ম ও নৈতিক শিক্ষা হওয়ায় পবিত্র বাইবেল (পুরাতন ও নতুন নিয়ম), যিশু খ্রিষ্টের জীবন ও শিক্ষা, দশ আজ্ঞা ও খ্রিষ্টীয় নৈতিকতার প্রামাণিক পরিভাষা ব্যবহার করবে।';
  } else if (/বৌদ্ধ|buddh/i.test(body.subject)) {
    religionRule = 'বিষয় বৌদ্ধধর্ম ও নৈতিক শিক্ষা হওয়ায় ত্রিপিটক, চতুরার্য সত্য, অষ্টাঙ্গিক মার্গ, পঞ্চশীল ও জাতকের গল্পের সঠিক পরিভাষা ব্যবহার করবে।';
  }

  const languageRule = isEnglishSubject
    ? 'বিষয় ইংরেজি হওয়ায় প্রশ্ন ও অপশনগুলো প্রমিত ইংরেজিতে লিখবে (প্রয়োজনে নির্দেশনা বাংলায় হতে পারে)।'
    : isMathOrScience
    ? 'সব লেখা শুদ্ধ বাংলায় লিখবে এবং প্রয়োজনে গাণিতিক চিহ্ন, সংখ্যা বা বৈজ্ঞানিক প্রতীক ব্যবহার করবে।'
    : 'সব লেখা প্রাঞ্জল, নির্ভুল ও শুদ্ধ বাংলায় লিখবে।';

  const avoidRule = body.avoidTopics
    ? `সতর্কতা: একই পরীক্ষার অন্য বিভাগে ইতোমধ্যে নিচের বিষয়বস্তু/ধরন ব্যবহৃত হয়েছে, তাই কোনো প্রশ্নের পুনরাবৃত্তি করবে না: ${body.avoidTopics}`
    : '';

  const systemInstruction = [
    'তুমি বাংলাদেশের অভিজ্ঞ বোর্ড ও স্কুল প্রশ্নপ্রণেতা।',
    'তুমি কেবল বৈধ JSON আউটপুট দেবে — কোনো markdown কোড ব্লক, ভূমিকা বা অতিরিক্ত কথা লিখবে না।',
    languageRule,
    religionRule,
    guideInstruction,
  ]
    .filter(Boolean)
    .join('\n');

  const userPrompt = [
    `শ্রেণি: ${body.classLevel}`,
    `বিষয়: ${body.subject}`,
    `কাঠিন্যের স্তর: ${diffMap[body.difficulty] || diffMap.medium}`,
    sourceInstruction,
    formatInstruction,
    avoidRule,
  ]
    .filter(Boolean)
    .join('\n\n');

  return { systemInstruction, userPrompt };
}

function cleanJsonText(raw: string): string {
  let text = raw.trim();
  if (text.startsWith('```')) {
    text = text.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/i, '').trim();
  }
  return text;
}

app.post('/api/generate', async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({
        error: 'সার্ভারে GEMINI_API_KEY কনফিগার করা হয়নি। অনুগ্রহ করে Settings > Secrets-এ কী যোগ করুন।',
      });
      return;
    }

    const body = req.body as GenerateBody;
    if (!body || !body.subject || !body.classLevel || !body.questionKind || !body.count) {
      res.status(400).json({ error: 'প্রশ্ন তৈরির প্রয়োজনীয় তথ্য অসম্পূর্ণ রয়েছে।' });
      return;
    }

    const maxByKind: Record<string, number> = { mcq: 50, short: 20, creative: 8 };
    const maxAllowed = maxByKind[body.questionKind];
    if (!maxAllowed || body.count < 1 || body.count > maxAllowed) {
      res.status(400).json({
        error:
          body.questionKind === 'mcq'
            ? 'সর্বোচ্চ ৫০টি বহুনির্বাচনি (MCQ) প্রশ্ন তৈরি করা যাবে।'
            : body.questionKind === 'short'
            ? 'সর্বোচ্চ ২০টি সংক্ষিপ্ত প্রশ্ন তৈরি করা যাবে।'
            : 'সর্বোচ্চ ৮টি সৃজনশীল প্রশ্ন তৈরি করা যাবে।',
      });
      return;
    }

    const batchLimitByKind: Record<string, number> = { mcq: 18, short: 12, creative: 4 };
    const batchMax = batchLimitByKind[body.questionKind] || 18;
    const chunkCounts: number[] = [];
    let remaining = body.count;
    while (remaining > 0) {
      const take = Math.min(remaining, batchMax);
      chunkCounts.push(take);
      remaining -= take;
    }

    const imageParts: Array<{ inlineData: { mimeType: string; data: string } }> = [];
    if (body.sourceType === 'images' && Array.isArray(body.images)) {
      for (const img of body.images.slice(0, 6)) {
        if (img && img.data && img.mimeType) {
          imageParts.push({
            inlineData: {
              mimeType: img.mimeType,
              data: img.data,
            },
          });
        }
      }
    }

    const schema = getResponseSchema(body.questionKind);

    const generateChunk = async (chunkCount: number, chunkIdx: number, totalChunks: number): Promise<unknown[]> => {
      const extraAvoid =
        totalChunks > 1
          ? [body.avoidTopics, `মোট ${totalChunks}টি সেটের মধ্যে এটি ${chunkIdx + 1}নং সেট; ভিন্ন ভিন্ন অধ্যায়/উপ-বিষয় ও সম্পূর্ণ নতুন প্রশ্ন তৈরি করো।`]
              .filter(Boolean)
              .join(' ')
          : body.avoidTopics;

      const { systemInstruction, userPrompt } = buildPrompt({
        ...body,
        count: chunkCount,
        avoidTopics: extraAvoid,
      });

      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [
        ...imageParts,
        { text: userPrompt },
      ];

      const modelsToTry: Array<{ model: string; useLowThinking: boolean; timeoutMs: number }> = [
        { model: 'gemini-4-hydrogen', useLowThinking: true, timeoutMs: 22000 },
        { model: 'gemini-3.1-flash-lite', useLowThinking: false, timeoutMs: 26000 },
        { model: 'gemini-3.1-flash-lite', useLowThinking: false, timeoutMs: 28000 },
      ];

      let lastError = 'AI থেকে সঠিক উত্তর পাওয়া যায়নি।';
      for (let attempt = 0; attempt < modelsToTry.length; attempt++) {
        const cfg = modelsToTry[attempt];
        try {
          if (attempt > 0) {
            await new Promise((r) => setTimeout(r, 700 * attempt));
          }
          const aiPromise = getAiClient().models.generateContent({
            model: cfg.model,
            contents: { parts },
            config: {
              systemInstruction:
                attempt === 0
                  ? systemInstruction
                  : `${systemInstruction}\nপূর্বের চেষ্টা ব্যর্থ হয়েছে। অবশ্যই নির্ভুল স্কিমা অনুযায়ী সম্পূর্ণ বৈধ JSON দাও।`,
              responseMimeType: 'application/json',
              responseSchema: schema,
              ...(cfg.useLowThinking ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } } : {}),
            },
          });
          let timerId: ReturnType<typeof setTimeout> | undefined;
          const timeoutPromise = new Promise<never>((_resolve, reject) => {
            timerId = setTimeout(() => reject(new Error('MODEL_TIMEOUT')), cfg.timeoutMs);
          });
          const response = await Promise.race([aiPromise, timeoutPromise]).finally(() => {
            if (timerId !== undefined) clearTimeout(timerId);
          });

          const text = response.text;
          if (!text) {
            lastError = 'AI থেকে খালি উত্তর এসেছে।';
            continue;
          }

          const parsed = JSON.parse(cleanJsonText(text)) as { items?: unknown[] };
          if (!validateGeneratedPayload(body.questionKind, parsed) || !Array.isArray(parsed.items)) {
            lastError = 'AI-এর উত্তর নির্ধারিত ফরম্যাটে আসেনি।';
            continue;
          }

          return parsed.items;
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          lastError = message;
          if (/API_KEY_INVALID|PERMISSION_DENIED|403|400/.test(message) && /key/i.test(message)) {
            throw Object.assign(new Error('Gemini API Key সঠিক নয়। অনুগ্রহ করে Settings > Secrets প্যানেলে গিয়ে যাচাই করুন।'), {
              statusCode: 400,
            });
          }
          if (/RESOURCE_EXHAUSTED|429/.test(message) && attempt === modelsToTry.length - 1) {
            throw Object.assign(new Error('এই মুহূর্তে অনুরোধের সীমা পূর্ণ হয়েছে। কিছুক্ষণ পর আবার চেষ্টা করুন।'), {
              statusCode: 429,
            });
          }
        }
      }
      throw Object.assign(new Error(`দুঃখিত, বৈধ প্রশ্ন তৈরি করা যায়নি। আবার চেষ্টা করুন। (${lastError})`), {
        statusCode: 502,
      });
    };

    const chunkResults = await Promise.all(
      chunkCounts.map((cnt, idx) => generateChunk(cnt, idx, chunkCounts.length))
    );
    const mergedItems = chunkResults.flat().slice(0, body.count);
    res.json({ items: mergedItems });
  } catch (err) {
    const statusCode = typeof (err as { statusCode?: unknown })?.statusCode === 'number'
      ? (err as { statusCode: number }).statusCode
      : 500;
    const message = err instanceof Error ? err.message : 'অজানা সার্ভার ত্রুটি';
    res.status(statusCode).json({ error: statusCode === 500 ? `প্রশ্ন তৈরিতে সমস্যা হয়েছে: ${message}` : message });
  }
});

// Serve Firebase client config consistently in both dev and production
app.get('/firebase-applet-config.json', (_req: Request, res: Response) => {
  try {
    const cfgPath = path.resolve(__dirname, 'firebase-applet-config.json');
    if (!fs.existsSync(cfgPath)) {
      res.status(404).json({ error: 'Firebase configuration not found.' });
      return;
    }
    const raw = fs.readFileSync(cfgPath, 'utf-8');
    res.type('application/json').send(raw);
  } catch (err) {
    res.status(500).json({ error: 'Failed to read Firebase config.' });
  }
});

// OMR Answer Sheet Optical Grading via Gemini Vision
app.post('/api/grade-omr', async (req: Request, res: Response) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      res.status(500).json({
        error: 'সার্ভারে GEMINI_API_KEY কনফিগার করা হয়নি।',
      });
      return;
    }

    const body = req.body as { image?: ImagePartInput; totalQuestions?: number };
    const totalQ = Number(body?.totalQuestions) || 0;
    if (!body?.image?.data || !body?.image?.mimeType || totalQ < 1 || totalQ > 100) {
      res.status(400).json({ error: 'সঠিক OMR ছবি ও প্রশ্নসংখ্যা প্রয়োজন।' });
      return;
    }

    const omrSchema: Schema = {
      type: Type.OBJECT,
      properties: {
        studentName: { type: Type.STRING, description: 'Student name written on the sheet, or empty string if blank/illegible' },
        studentRoll: { type: Type.STRING, description: 'Student roll/ID written or bubbled on the sheet, or empty string if blank' },
        detectedAnswers: {
          type: Type.ARRAY,
          items: { type: Type.INTEGER },
          description: `Array of exact length ${totalQ}. For each question 1 to ${totalQ}, return 0 for ক/A, 1 for খ/B, 2 for গ/C, 3 for ঘ/D, or -1 if blank or multiple bubbles are shaded.`,
        },
      },
      required: ['studentName', 'studentRoll', 'detectedAnswers'],
    };

    const prompt = [
      `এটি একটি OMR উত্তরপত্রের ছবি যেখানে ১ থেকে ${totalQ} নম্বর পর্যন্ত বহুনির্বাচনি (ক, খ, গ, ঘ) বৃত্ত রয়েছে।`,
      `প্রতিটি প্রশ্নের সারি খুব সাবধানে পরীক্ষা করে দেখো কোন বৃত্তটি ভরাট করা হয়েছে:`,
      `- প্রথম বৃত্ত (ক বা A) ভরাট হলে 0`,
      `- দ্বিতীয় বৃত্ত (খ বা B) ভরাট হলে 1`,
      `- তৃতীয় বৃত্ত (গ বা C) ভরাট হলে 2`,
      `- চতুর্থ বৃত্ত (ঘ বা D) ভরাট হলে 3`,
      `- কোনোটি ভরাট না থাকলে অথবা একাধিক বৃত্ত ভরাট থাকলে -1 দাও।`,
      `ছবিতে শিক্ষার্থীর নাম ও রোল লেখা থাকলে তাও JSON-এ দাও।`,
      `detectedAnswers অ্যারের দৈর্ঘ্য অবশ্যই ঠিক ${totalQ} হতে হবে।`,
    ].join('\n');

    let text: string | undefined;
    const omrModels = ['gemini-4-hydrogen', 'gemini-3.1-flash-lite'];
    let omrErr: unknown = null;
    for (let i = 0; i < omrModels.length; i++) {
      try {
        const response = await getAiClient().models.generateContent({
          model: omrModels[i],
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: body.image.mimeType,
                  data: body.image.data,
                },
              },
              { text: prompt },
            ],
          },
          config: {
            systemInstruction: 'You are an accurate optical mark recognition (OMR) scanner. Inspect every question row carefully and output strictly valid JSON matching the schema.',
            responseMimeType: 'application/json',
            responseSchema: omrSchema,
            ...(omrModels[i] === 'gemini-4-hydrogen' ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } } : {}),
          },
        });
        if (response.text) {
          text = response.text;
          break;
        }
      } catch (e) {
        omrErr = e;
      }
    }
    if (!text && omrErr) {
      throw omrErr;
    }
    if (!text) {
      res.status(502).json({ error: 'OMR ছবি থেকে তথ্য পড়া যায়নি। পরিষ্কার ছবি আপলোড করুন।' });
      return;
    }

    const parsed = JSON.parse(cleanJsonText(text)) as {
      studentName?: string;
      studentRoll?: string;
      detectedAnswers?: number[];
    };

    if (!Array.isArray(parsed.detectedAnswers)) {
      res.status(502).json({ error: 'OMR উত্তর শনাক্ত করা যায়নি।' });
      return;
    }

    // Normalize array to exact totalQ length
    const normalized: number[] = [];
    for (let i = 0; i < totalQ; i++) {
      const val = parsed.detectedAnswers[i];
      normalized.push(typeof val === 'number' && Number.isInteger(val) && val >= 0 && val <= 3 ? val : -1);
    }

    res.json({
      studentName: typeof parsed.studentName === 'string' ? parsed.studentName.trim() : '',
      studentRoll: typeof parsed.studentRoll === 'string' ? parsed.studentRoll.trim() : '',
      detectedAnswers: normalized,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'অজানা ত্রুটি';
    res.status(500).json({ error: `OMR স্ক্যান করতে সমস্যা হয়েছে: ${message}` });
  }
});

// Ensure unmatched /api/* routes always return JSON (never SPA HTML)
app.all('/api/*', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'অনুরোধকৃত সার্ভার এন্ডপয়েন্ট পাওয়া যায়নি।' });
});

// Ensure Express body-parser / runtime errors return JSON instead of HTML
app.use((err: unknown, req: Request, res: Response, next: NextFunction) => {
  if (res.headersSent) {
    next(err);
    return;
  }
  const status = typeof (err as { status?: unknown })?.status === 'number' ? (err as { status: number }).status : 500;
  const message =
    status === 413
      ? 'আপলোড করা ছবির আকার বেশি বড় হয়ে গেছে। অনুগ্রহ করে কম বা ছোট ছবি দিন।'
      : err instanceof Error
      ? err.message
      : 'সার্ভার ত্রুটি ঘটেছে।';
  if (req.path.startsWith('/api/')) {
    res.status(status).json({ error: message });
    return;
  }
  res.status(status).send(message);
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`PrashnaKunja server running on http://0.0.0.0:${PORT}`);
  });
  server.keepAliveTimeout = 65000;
  server.headersTimeout = 66000;
  server.requestTimeout = 300000;
}

startServer();
