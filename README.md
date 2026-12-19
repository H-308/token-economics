# ערכת התחלה: Token Economics לסוכן המחקר של "אופק רכב"

החברה, המסמכים, האתרים והנתונים דמיוניים, ונכתבו לצורך התרגיל. זה אותו סוכן מחקר משיעור 4, עם אותו dataset ואותם evaluators.

הסוכן עובר את שער האיכות, אבל עולה יותר מדי. כל תשובה רצה על Sonnet, בלי cache, וצוות הכספים ביקש לחתוך את העלות לחצי עד הרבעון הבא. **המשימה שלך: להוריד את העלות לתשובה, בלי לפגוע באיכות שמדדנו בשיעור 4, ובלי שהסוכן יהיה איטי יותר.** את זה עושים בשני כלים מהשיעור: prompt caching ו־model routing. כל שינוי נמדד באותה צורה: איכות, עלות וזמן, על אותו dataset.

## מה יש בתיקייה

| קובץ / תיקייה | מה זה |
|---|---|
| `research/agent.py` | הסוכן: שני כלים (`search`, `fetch`) ולולאה. מחזיר גם עלות, זמן ופירוק של ה־tokens |
| `research/llm.py` | `build_request`: הבקשה למודל, בדיוק הארגומנטים של `client.messages.create` (שלב 2a). ושני "מודלים": מדומה ו־Claude |
| `research/prompts.py` | ההנחיות. `v4` היא מה שרץ בפרודקשן (שלב 2b) |
| `research/router.py` | `route` ו־`needs_escalation`: איזה מודל עונה על איזו שאלה (שלב 3) |
| `research/configs.py` | התצורות שמודדים: מודל, cache, router. `ACTIVE` היא מה שבפרודקשן |
| `research/pricing.py` | מחירי המודלים, ומהירות המודל המדומה |
| `research/sim_cache.py` | ה־cache המדומה, עם הכללים של ה־Claude API |
| `bench.py` | מודד תצורה אחת או כמה: איכות, עלות לתשובה, p50 ו־p95 |
| `compare_configs.py` | משווה תצורות, לפי קטגוריה, ובוחר לפי כללים |
| `evals/` | ה־dataset וה־evaluators משיעור 4, מוכנים |
| `gate.py`, `thresholds.json` | השער משיעור 4, עם כלל תקציב (האתגר) |
| `REPORT.md` | תבנית הדוח |

## התקנה

נדרש Python 3.10 ומעלה. אם הערכה של שיעור 4 עבדה אצלך, גם זו תעבוד.

```
pip install -r requirements.txt
python check_setup.py
python bench.py --config baseline --only s01,c01 --trials 1
```

**Langfuse:** אותם מפתחות משיעורים 3 ו־4. מעתיקים את `.env.example` ל־`.env` ומדביקים. בלי מפתחות הכול עובד מקומית, והתוצאות נשמרות ב־`runs/`. עם מפתחות, כל תצורה היא experiment ב־Langfuse, ובכל trace רואים לכל קריאה למודל את ה־tokens לפי סוג (רגיל, נקרא מה־cache, נכתב ל־cache) ואת העלות.

**ה־dataset שלך משיעור 4:** בערכה יש 20 משימות ב־`evals/tasks.jsonl`, ו־10 משימות לדוגמה ב־`evals/my_tasks.jsonl`. אפשר להחליף את הקובץ השני ב־`my_tasks.jsonl` שכתבת בשיעור 4. כך גם המדידה כאן נשענת על המשימות שלך.

**בלי מפתח של Claude.** ברירת המחדל, `LLM_BACKEND=sim`, היא מודל מדומה בשלושה גדלים, כמו Claude: Haiku, Sonnet ו־Opus. הוא לא באמת מחכה. הוא מחשב כמה זמן מודל אמיתי בגודל הזה היה לוקח, ומחייב לפי המחירים האמיתיים. התוצאות קבועות: אותה הרצה נותנת אותם מספרים.

## איך קוראים את הפלט של `bench.py`

```
config                $/task     p50     p95  cache prefix  haiku    pass vital  grnd
baseline           $  0.0158    9.0s   13.9s     0%     0%     0%    0.93  0.93  0.88
```

| עמודה | מה זה |
|---|---|
| `$/task` | עלות ממוצעת של ריצה אחת של משימה אחת. כל הקריאות למודל, לפי סוג ה־token |
| `p50`, `p95` | שניות לריצה: החציון, והזנב האיטי (95% מהריצות מהירות יותר) |
| `cache` | איזה חלק מכל ה־input נקרא מה־cache |
| `prefix` | באיזה חלק מהריצות כבר **הקריאה הראשונה** קראה משהו מה־cache. בקריאה הראשונה אין עוד שיחה. אפשר לקרוא רק את מה שזהה בכל ריצה: ה־tools וה־system prompt |
| `haiku` | איזה חלק מהתשובות הגיע מ־Haiku |
| `pass`, `vital`, `grnd` | איכות, כמו בשיעור 4: `task_pass_rate`, `vital_covered`, `groundedness` |

## השלבים

### 1. מדידה לפני שינוי (20 דקות)

```
python bench.py --config baseline
```

1. רשמי בדוח את השורה של `baseline`. זה המצב בפרודקשן, וכל שינוי יימדד מולו.
2. פתחי ב־`runs/baseline.json` משימה אחת, ובדקי ב־`trials` כמה עלתה וכמה זמן לקחה. עם מפתחות, פתחי את ה־trace שלה ב־Langfuse: כמה קריאות למודל, וכמה tokens נכנסו לכל אחת? למה ה־input של הקריאה השלישית גדול בהרבה מזה של הראשונה?
3. חשבי: אם הסוכן עונה על 2,000 שאלות ביום, כמה זה עולה בחודש?

### 2. Prompt caching (45 דקות)

**2a. להפעיל.** ב־`research/llm.py`, בפונקציה `build_request`, ממשי את שני ה־breakpoints. ההסבר המלא נמצא ב־docstring של הפונקציה:
- `cache_control` על ה־system prompt. ה־tools וה־system זהים בכל ריצה, ולכן כל משימה יכולה לקרוא אותם מה־cache.
- `cache_control` ברמת הבקשה (automatic caching). הוא מסמן את הבלוק האחרון, וכך כל סבב בלולאה קורא את כל השיחה עד עכשיו מה־cache.

```
python bench.py --config cached --name cached-before-fix
```

`cache` צריך לעלות מ־0%. אבל הסתכלי על `prefix`.

**2b. למצוא את מה ששובר את ה־cache.** אם `prefix` הוא 0%, משהו בתחילת הבקשה משתנה מריצה לריצה, ושום משימה לא קוראת את ה־system prompt שמשימה אחרת כתבה. פתחי את `research/prompts.py` ומצאי את הסיבה. תקני כך שהמידע לא ילך לאיבוד: צוות הלוגים עדיין צריך את מזהה הריצה. רמז: גם `first_message` נמצאת שם.

```
python bench.py --config cached
python compare_configs.py baseline cached-before-fix cached
```

בדוח: כמה חסך ה־cache לפני התיקון וכמה אחריו, ומה קרה ל־p50. למה ה־cache חוסך הרבה כסף ומעט זמן בסוכן הזה? רמז: איפה הולך רוב הזמן של קריאה, בקריאת ה־input או בכתיבת ה־output?

### 3. Model routing (50 דקות)

**3a. איפה המודל הזול נכשל.**

```
python bench.py --config haiku,opus
python compare_configs.py cached haiku opus
```

Haiku זול פי 20 בערך. הסתכלי על הטבלה לפי קטגוריה ועל רשימת המשימות שנכשלו. באילו סוגי שאלות הוא נכשל? פתחי שתיים מהן ב־`runs/haiku.json` וקראי את התשובות. ומה עם Opus: האם האיכות שלו מצדיקה את המחיר?

**3b. router.** ב־`research/router.py`, בפונקציה `route`, כתבי כללים על הטקסט של השאלה: אילו שאלות הולכות ל־Sonnet, ואילו ל־Haiku. אסור להסתכל על `metadata` של ה־dataset: בפרודקשן אף אחד לא מתייג את השאלות.

```
python bench.py --config routed
python compare_configs.py cached haiku routed
```

המטרה: איכות כמו `cached`, ובכמה שיותר שאלות על Haiku.

**3c. cascade.** ב־`needs_escalation`, באותו קובץ, כתבי בדיקות זולות בקוד. Haiku עונה ראשון, ואם הבדיקה נכשלת, אותה שאלה רצה שוב על Sonnet. גם כאן מותר להסתכל רק על מה שהריצה רשמה (`citations`, `fetched`, `report`), ולא על התשובה הנכונה.

```
python bench.py --config cascade
```

שימי לב לעמודה `escal` ב־`compare_configs.py`, ול־p95: שאלה שעברה ל־Sonnet שילמה פעמיים, בכסף ובזמן.

### 4. ההחלטה (15 דקות)

```
python compare_configs.py baseline cached haiku opus routed cascade --max-p95 15
```

הכלל: מותר לאבד לכל היותר 3 נקודות ב־pass rate, ואף קטגוריה לא יורדת ביותר מ־20 נקודות. מבין התצורות שעומדות בכלל, הזולה מנצחת. הכללים כתובים בראש `compare_configs.py`, ומשנים אותם בפרמטרים. בדוח: איזו תצורה נבחרה, כמה היא חוסכת, ומה היית בודקת לפני שמעבירים אותה לפרודקשן עם Claude אמיתי.

### 5. דוח (10 דקות)

`REPORT.md`: הטבלה לפני ואחרי, מה שבר את ה־cache ואיך תיקנת, כללי ה־router, וההחלטה. עם מפתחות: קישור להשוואת ה־experiments ב־Langfuse.

### 6. אתגר: שער תקציב

ב־`thresholds.json` יש עכשיו חלק `perf`: עלות לתשובה ו־p95. בפונקציה `check` שב־`gate.py`, ממשי את הכלל: ערך חסר נחשב כישלון, וגם ערך מעל `max`.

```
python gate.py --config baseline
python gate.py --config routed --approve
```

`baseline` צריכה להיחסם על העלות. תצורה שעוברת נשמרת ב־`baseline.json`. בריפו מהשיעור הקודם: PR שמשנה את `ACTIVE` ב־`research/configs.py` לתצורה שבחרת. ה־workflow צריך לעבור. PR שני מעביר הכול ל־`haiku`, וצריך להיחסם על איכות.

## איך המודל המדומה מתנהג

| | Haiku | Sonnet | Opus |
|---|---|---|---|
| מחיר input / output ($ למיליון) | 0.10 / 0.50 | 2 / 10 | 4 / 20 |
| קריאה מה־cache / כתיבה ל־cache | 0.01 / 0.125 | 0.10 / 2.50 | 0.20 / 5.00 |
| זמן עד ה־token הראשון (בלי input) | 0.30 ש׳ | 0.55 ש׳ | 0.80 ש׳ |
| עיבוד 1,000 tokens של input | 0.04 ש׳ | 0.12 ש׳ | 0.20 ש׳ |
| כתיבה (tokens לשנייה) | 170 | 75 | 48 |
| טעויות | מתעלם מ"כל חלקי השאלה", בחצי מהמקרים מפספס מסמך שהוחלף, ומבלבל מקורות קצת יותר | כמו בשיעור 4 | קצת פחות טעויות מ־Sonnet |

- **ה־cache המדומה** עובד לפי הכללים של ה־Claude API: התאמה של prefix בדיוק, החל מההתחלה. מינימום של 512 tokens, ומתחתיו אין cache, בלי שגיאה. ה־cache חי 5 דקות, והוא נפרד לכל מודל. קריאה מה־cache מהירה פי 10 מעיבוד מלא.
- **הזמן המדומה** משתנה קצת מריצה לריצה, כמו באמת. לכן p95 גבוה מ־p50.
- **הכללים בהנחיה** (`רק מקור שפתחת`, `בתוקף`, `כל חלקי השאלה` ואחרים) פועלים כמו בשיעור 4.

## בונוס: Claude אמיתי

ב־`.env`: `LLM_BACKEND=anthropic` ו־`ANTHROPIC_API_KEY=...`. עכשיו הזמן נמדד, וה־cache הוא ה־cache האמיתי של Anthropic. בדקי ב־Langfuse שהקריאה השנייה בכל ריצה מראה `cache_read_input_tokens`. ריצה מלאה של תצורה אחת, 30 משימות כפול 3 ניסיונות, עולה כמה דולרים. כדאי להתחיל ב־`--only` וב־`--trials 1`.

## תקלות נפוצות

| מה רואים | מה עושים |
|---|---|
| `cache` הוא 0% אחרי 2a | `build_request` לא מחזירה את הסימונים. ודאי ש־`req["system"]` היא רשימה עם בלוק אחד, ושיש `req["cache_control"]` |
| `prefix` הוא 0% | זה שלב 2b: משהו ב־system prompt משתנה בכל ריצה |
| `routed` זהה ל־`cached` | `route` עדיין מחזירה `SONNET` לכל השאלות |
| `no configuration 'x'` | השם לא נמצא ב־`CONFIGS` שב־`research/configs.py` |
