# Study Master (SM AI) — Android APK তৈরির নির্দেশিকা

এই প্রজেক্টটি সরাসরি Android APK বানানোর জন্য সম্পূর্ণভাবে প্রস্তুত করা হয়েছে (`manifest.json`, `capacitor.config.ts`, `.github/workflows/build-apk.yml`, এবং `public/.well-known/assetlinks.json` যুক্ত আছে)।

> **গুরুত্বপূর্ণ তথ্য:** এই অনলাইন সার্ভার কনটেইনারে Java JDK ও Android SDK (`gradle` / `apksigner`) না থাকায় সার্ভার থেকে সরাসরি বাইনারি `.apk` ফাইল কম্পাইল করা সম্ভব নয়। নিচের যেকোনো একটি সহজ পদ্ধতিতে কয়েক মিনিটে আসল `.apk` ফাইল তৈরি ও ডাউনলোড করতে পারবেন:

---

## পদ্ধতি ১: মোবাইল বা ব্রাউজার থেকে ১ ক্লিকে APK তৈরি (PWABuilder)

> **লক্ষ্য করুন:** প্রিভিউ/শেয়ার লিংক (`ais-pre-...`) পাবলিকলি ওপেন হওয়ার জন্য আগে AI Studio-র উপরের ডানদিকের **Deploy / Share** বাটন থেকে অ্যাপটি ডিপ্লয় করতে হবে (ডিপ্লয় না করলে `404 Page not found` দেখাবে)। আপনি চাইলে Render (`render.yaml`) বা নিজস্ব ডোমেইনেও হোস্ট করতে পারেন।

1. ডিপ্লয় করা লাইভ পাবলিক URL কপি করুন (ব্রাউজারে ইনকগনিটো ট্যাবে খুলে নিশ্চিত হোন এটি `404` না দিয়ে সরাসরি অ্যাপ দেখাচ্ছে)।
2. **[PWABuilder](https://www.pwabuilder.com/)** ওয়েবসাইটে যান এবং আপনার লাইভ URL-টি পেস্ট করে **Start** চাপুন।
3. **Package For Stores** → **Android** → **Generate Package** ক্লিক করুন।
4. প্রাপ্ত ZIP-এর ভেতরেই আপনার ইনস্টলযোগ্য **`.apk`** ফাইল পাবেন!

---

## পদ্ধতি ২: GitHub Actions দিয়ে অটোমেটিক APK বিল্ড (ফ্রি, পিসি ছাড়াই)

1. আপনার অ্যাপের প্রজেক্ট ZIP ডাউনলোড করে GitHub-এ একটি নতুন Repository-তে আপলোড/পুশ করুন।
2. GitHub Repository → **Actions** ট্যাবে গিয়ে **Build Android APK** workflow-টি রান করুন (অথবা `main` ব্রাঞ্চে পুশ করলেই অটো রান হবে)।
3. বিল্ড শেষ হলে **Artifacts** সেকশন থেকে সরাসরি **`Study-Master-SM-AI-APK` (`app-debug.apk`)** ডাউনলোড করে Android ফোনে ইনস্টল করুন।

---

## পদ্ধতি ৩: পিসিতে Android Studio / Capacitor দিয়ে লোকাল APK বিল্ড

পিসিতে Node.js এবং Android Studio (Java 21 + Android SDK) থাকলে নিচের কমান্ডগুলো চালান:

```bash
npm install
npm run build
npm install --no-save @capacitor/core @capacitor/cli @capacitor/android
npx cap add android
npx cap sync android
cd android && ./gradlew assembleDebug
```

তৈরি হওয়া APK ফাইল পাবেন:
`android/app/build/outputs/apk/debug/app-debug.apk`
