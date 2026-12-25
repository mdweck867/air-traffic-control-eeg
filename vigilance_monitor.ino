// vigilance_monitor.ino
// Attention-lapse monitor for vigilance jobs (lifeguard, air traffic control),
// running entirely on an Arduino UNO R4 Minima with one BioAmp EXG Pill on the forehead.
//
// How it works: every 0.5 s it measures brain-rhythm power in 5 bands (Goertzel, 1-39 Hz) over
// the last 2 s and asks whether the pattern is closer to your ENGAGED calibration or your
// ZONED-OUT calibration -> attention score from 0 (zoned out) to 1 (engaged).
// Windows containing blinks or movement are skipped (they are ~100x larger than brain signals).
//
// Alerts (printed in the Serial Monitor at 115200 baud, and the built-in LED turns on):
//   >>> ATTENTION LAPSE  - attention score stayed below LAPSE_PROB for LAPSE_SECONDS
//   >>> OK               - back to normal (prints how long the lapse lasted)
// Type s + Enter for a session summary (lapses, total time lapsed, % of time attentive).
// Optional, off by default: blink-based drowsiness alerts (USE_BLINK_ALERTS).
//
// Calibration (about 1.7 minutes, guided in the Serial Monitor):
//   ENGAGED    45 s: actively watch your scene (lifeguard simulator, a busy video, etc.) and track
//                    everything that happens, as if on duty.
//   ZONED OUT  45 s: keep looking at the same screen, same posture, but let your mind drift: stare
//                    blankly and stop following what happens.
//   Type r + Enter (or press RESET) to recalibrate.  s + Enter = session summary.
//
// Electrodes (all bare skin):
//   IN+  left forehead, about 2 cm above the middle of the left eyebrow
//   IN-  bony bump behind the LEFT ear
//   REF  bony bump behind the RIGHT ear
// Wiring: BioAmp VCC -> 5V, GND -> GND, OUT -> A0 (check VCC/GND twice: swapping them destroys the board).
// Optional buzzer: + leg to pin 8, - leg to GND.
// Safety: laptop on battery (charger unplugged) while electrodes are on.
// This is a research prototype, not a certified safety device.

// ------------------------------------------------------------------ settings
const float LAPSE_PROB        = 0.35;   // attention score below this counts as "zoned out"
const float LAPSE_SECONDS     = 5.0;    // ...for this long -> ATTENTION LAPSE
const float RECOVER_PROB      = 0.55;   // score must climb back above this to clear the lapse
const float CLOSURE_MS        = 1000;   // eyes closed longer than this -> DROWSY right away
const int   LONG_BLINKS_LIMIT = 3;      // this many long blinks within 60 s -> DROWSY
const float LONG_BLINK_FACTOR = 1.6;    // "long" = this many times your normal blink length...
const float LONG_BLINK_MIN_MS = 400;    // ...and at least this long
const float MIN_BLINK_MS      = 60;     // shorter events are noise, not blinks
const float SMOOTH            = 0.6;    // smoothing of the attention score (0 = none)
const float ARTIFACT_X        = 2.5;    // windows with slow swings > this x typical (blinks, movement) are skipped
const float BLINK_X           = 3.0;    // slow swings > this x typical count as a blink
const float MAX_CLOSURE_MS    = 4000;   // a "closure" that never ends within this is electrode drift
const bool  PRINT_STATUS      = true;   // print a status line every 0.5 s
const bool  USE_BLINK_ALERTS  = false;  // also alert on drowsiness (eye closures / long blinks) - experimental
const bool  PRINT_BLINKS      = false;  // print each blink's length (for tuning the blink alerts)
const int   BUZZER_PIN        = 8;      

const int   EEG_PIN           = A0;
const unsigned long SAMPLE_US = 3906;                    // 256 samples per second
const float FS                = 1000000.0 / SAMPLE_US;
const int   SPS               = 256;
const int   WIN               = 512;                     // 2 s analysis window
const int   STEP              = 128;                     // a decision every 0.5 s

// Brain-rhythm bands, measured with the Goertzel algorithm at these frequencies (Hz).
const int   N_BANDS = 5;
const float BAND_FREQS[] = {1, 2, 3,                          // delta
                            4, 5, 6, 7,                       // theta
                            8, 9, 10, 11, 12,                 // alpha
                            13, 15, 17, 19, 21, 23, 25, 27, 29,   // beta
                            31, 33, 35, 37, 39};              // gamma
const int   BAND_START[N_BANDS + 1] = {0, 3, 7, 12, 21, 26};
const int   FIRST_BAND = 0;            // first band used for classification (0 = all five)

const int   N_STATES = 2;
const char* STATE_NAMES[N_STATES] = {"ENGAGED", "ZONED OUT"};

// ------------------------------------------------------------------ calibration schedule
struct Phase { const char* msg; int seconds; int state; };
const Phase PHASES[] = {
  {"Get ready: ENGAGED - watch your scene closely and track everything, as if on duty.", 6, -1},
  {"ENGAGED - stay sharp, follow everything...", 45, 0},
  {"Get ready: ZONED OUT - same screen and posture, but let your mind drift and stare blankly.", 6, -1},
  {"ZONED OUT - let your mind wander...", 45, 1},
};
const int N_PHASES = sizeof(PHASES) / sizeof(PHASES[0]);
const int SKIP_S = 3;                  // ignore the first 3 s of each block

// ------------------------------------------------------------------ state: EEG windows
float buf[WIN];
float work[WIN];
float hann[WIN];
int   head = 0;
long  totalSamples = 0;
int   sinceDecision = 0;
unsigned long nextSampleUs;

int   phase = 0;
long  phaseSamples = 0;

const int MAX_CAL = 200;
float calFeat[MAX_CAL][N_BANDS];
float calSize[MAX_CAL];
int   calState[MAX_CAL];
int   calHalf[MAX_CAL];
int   nCal = 0;

float centroid[N_STATES][N_BANDS];
float pooledSd[N_BANDS];
float artifactThreshold = 1e9;
bool  calibrated = false;

float attention = 0.5;                 // smoothed probability of ENGAGED
float lowSeconds = 0;                  // how long the score has been below LAPSE_PROB
float highSeconds = 0;

// ------------------------------------------------------------------ state: blinks
float dcBase = 0;                      // slowly tracks the signal's resting level
const int MA_LEN = 32;                 // 1/8 s moving average isolates slow swings (blinks)
float maBuf[MA_LEN];
float maSum = 0;
int   maIdx = 0;

float blinkThreshold = 0;              // 0 = not set yet
bool  inBlink = false;
long  blinkStart = 0;
float blinkPeak = 0;
bool  blinkArmed = true;               // a new blink can start only after the signal settles

const int MAX_BLINKS = 100;
float calBlinkMs[MAX_BLINKS];          // blink lengths measured during ENGAGED calibration
int   nCalBlinks = 0;
float normalBlinkMs = 250;
float longBlinkMs = 400;

const int RING = 32;
float blinkTimes[RING];                // times (s) of recent blinks
float longBlinkTimes[RING];            // times (s) of recent long blinks
int   nBlinkTimes = 0, nLongTimes = 0;
float lastClosureTime = -1e9;
float lastClosureMs = 0;

// ------------------------------------------------------------------ session stats
float monitorStart = 0;                // when monitoring began (s)
int   nLapses = 0;
float lapseStart = 0;
float totalLapseSec = 0;
float longestLapseSec = 0;
float attentionSum = 0;
long  attentionCount = 0;

// ------------------------------------------------------------------ alarm state
enum Status { ST_NONE, ST_OK, ST_LAPSE, ST_DROWSY };
Status status = ST_NONE;
void setStatus(Status s);              // declared here because it uses the Status type

float nowSeconds() { return totalSamples / (float)SPS; }

// ------------------------------------------------------------------ signal processing
float goertzelPower(const float* x, float f) {
  float coeff = 2.0 * cos(2.0 * PI * f / FS);
  float s1 = 0, s2 = 0;
  for (int k = 0; k < WIN; k++) {
    float s0 = x[k] + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  return s1 * s1 + s2 * s2 - coeff * s1 * s2;
}

// log10 band powers of the last 2 s; returns the size of slow swings (peak-to-peak of the signal
// averaged over 1/8 s chunks): large for blinks and movement, while brain rhythms mostly average out.
float analyzeWindow(float* feat) {
  float mean = 0;
  for (int k = 0; k < WIN; k++) mean += buf[k];
  mean /= WIN;
  float lo = 1e9, hi = -1e9, chunk = 0;
  for (int k = 0; k < WIN; k++) {
    float v = buf[(head + k) % WIN] - mean;                 // oldest -> newest
    work[k] = v * hann[k];
    chunk += v;
    if ((k + 1) % 32 == 0) {
      chunk /= 32;
      if (chunk < lo) lo = chunk;
      if (chunk > hi) hi = chunk;
      chunk = 0;
    }
  }
  for (int b = 0; b < N_BANDS; b++) {
    float p = 0;
    for (int j = BAND_START[b]; j < BAND_START[b + 1]; j++) p += goertzelPower(work, BAND_FREQS[j]);
    p /= (BAND_START[b + 1] - BAND_START[b]);
    feat[b] = log10(p + 1e-6);
  }
  return hi - lo;
}

float medianOf(const float* v, int n) {
  static float tmp[MAX_CAL];
  for (int i = 0; i < n; i++) {
    float x = v[i];
    int j = i - 1;
    while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
    tmp[j + 1] = x;
  }
  if (n == 0) return 0;
  return (n % 2) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

// ------------------------------------------------------------------ blinks
void addTime(float* ring, int& n, float t) {
  if (n < RING) { ring[n++] = t; return; }
  for (int i = 1; i < RING; i++) ring[i - 1] = ring[i];
  ring[RING - 1] = t;
}

int countSince(const float* ring, int n, float since) {
  int c = 0;
  for (int i = 0; i < n; i++) if (ring[i] >= since) c++;
  return c;
}

void onBlink(float ms) {
  float t = nowSeconds();
  if (phase < N_PHASES) {                                   // calibrating
    if (PHASES[phase].state == 0 && nCalBlinks < MAX_BLINKS) calBlinkMs[nCalBlinks++] = ms;
    return;
  }
  addTime(blinkTimes, nBlinkTimes, t);
  if (ms >= longBlinkMs) addTime(longBlinkTimes, nLongTimes, t);
}

// Called for every sample: separates slow swings and times each blink.
// A blink starts when the slow signal rises above blinkThreshold and ends when it falls below
// half of its peak. An eye closure only counts once the eyes OPEN again (signal comes back
// down) - a swing that never comes back within MAX_CLOSURE_MS is electrode drift, not eyes,
// so it is thrown away and the baseline is reset.
void resetSlow(float x) {
  dcBase = x;
  for (int k = 0; k < MA_LEN; k++) maBuf[k] = 0;
  maSum = 0;
}

void trackBlinks(float x) {
  if (totalSamples == 1) dcBase = x;
  dcBase += (inBlink ? 0.0002 : 0.002) * (x - dcBase);       // ~2 s time constant, much slower during blinks
  float v = x - dcBase;
  maSum += v - maBuf[maIdx];
  maBuf[maIdx] = v;
  maIdx = (maIdx + 1) % MA_LEN;
  float slow = fabs(maSum / MA_LEN);
  if (blinkThreshold <= 0) return;

  if (!inBlink && !blinkArmed && slow < blinkThreshold) blinkArmed = true;   // tail has settled
  if (!inBlink && blinkArmed && slow > blinkThreshold) {
    inBlink = true;
    blinkArmed = false;
    blinkStart = totalSamples;
    blinkPeak = slow;
  } else if (inBlink) {
    if (slow > blinkPeak) blinkPeak = slow;
    float ms = (totalSamples - blinkStart) * 1000.0 / SPS;
    if (ms > MAX_CLOSURE_MS) {                               // never came back: drift / electrode shift
      inBlink = false;
      blinkArmed = false;
      resetSlow(x);
      if (PRINT_BLINKS && phase >= N_PHASES) Serial.println("  (slow drift ignored - check electrode contact)");
      return;
    }
    if (slow < 0.5 * blinkPeak) {                            // eyes open again: blink ended
      inBlink = false;
      if (ms < MIN_BLINK_MS) return;
      if (ms >= CLOSURE_MS && phase >= N_PHASES) {           // a real eye closure
        lastClosureTime = nowSeconds();
        lastClosureMs = ms;
      }
      if (PRINT_BLINKS && phase >= N_PHASES) {
        Serial.print("  blink ");
        Serial.print(ms, 0);
        Serial.println(ms >= CLOSURE_MS ? " ms  <- eyes closed" : ms >= longBlinkMs ? " ms  <- long" : " ms");
      }
      onBlink(ms);
    }
  }
}

// ------------------------------------------------------------------ calibration
void startCalibration() {
  phase = 0;
  phaseSamples = 0;
  nCal = 0;
  nCalBlinks = 0;
  calibrated = false;
  blinkThreshold = 0;
  inBlink = false;
  blinkArmed = true;
  nBlinkTimes = nLongTimes = 0;
  lastClosureTime = -1e9;
  attention = 0.5;
  lowSeconds = highSeconds = 0;
  nLapses = 0; totalLapseSec = longestLapseSec = 0; attentionSum = 0; attentionCount = 0;
  setStatus(ST_NONE);
  Serial.println();
  Serial.println("=== CALIBRATION (about 1.7 minutes). Sit still, relax your jaw and forehead. ===");
  Serial.println(PHASES[0].msg);
}

bool fitModel(bool onlyFirstHalf) {
  float sum[N_STATES][N_BANDS] = {};
  int cnt[N_STATES] = {};
  for (int i = 0; i < nCal; i++) {
    if (calSize[i] > artifactThreshold || (onlyFirstHalf && calHalf[i] != 0)) continue;
    for (int b = FIRST_BAND; b < N_BANDS; b++) sum[calState[i]][b] += calFeat[i][b];
    cnt[calState[i]]++;
  }
  for (int s = 0; s < N_STATES; s++) {
    if (cnt[s] < 3) return false;
    for (int b = FIRST_BAND; b < N_BANDS; b++) centroid[s][b] = sum[s][b] / cnt[s];
  }
  float ss[N_BANDS] = {};
  int n = 0;
  for (int i = 0; i < nCal; i++) {
    if (calSize[i] > artifactThreshold || (onlyFirstHalf && calHalf[i] != 0)) continue;
    for (int b = FIRST_BAND; b < N_BANDS; b++) {
      float d = calFeat[i][b] - centroid[calState[i]][b];
      ss[b] += d * d;
    }
    n++;
  }
  for (int b = FIRST_BAND; b < N_BANDS; b++) pooledSd[b] = sqrt(ss[b] / max(n - N_STATES, 1)) + 1e-3;
  return true;
}

// Probability of ENGAGED: closer to the ENGAGED centroid (in units of typical spread) = higher.
float engagedProb(const float* feat) {
  float d2[N_STATES];
  for (int s = 0; s < N_STATES; s++) {
    d2[s] = 0;
    for (int b = FIRST_BAND; b < N_BANDS; b++) {
      float z = (feat[b] - centroid[s][b]) / pooledSd[b];
      d2[s] += z * z;
    }
  }
  float diff = 0.5 * (d2[0] - d2[1]);                        // log-odds of ZONED OUT vs ENGAGED
  if (diff > 30) diff = 30;
  if (diff < -30) diff = -30;
  return 1.0 / (1.0 + exp(diff));
}

// Thresholds from the ENGAGED windows: typical size of slow swings -> blink and movement levels.
void setThresholdsFromEngaged() {
  float sizes[MAX_CAL];
  int n = 0;
  for (int i = 0; i < nCal; i++) if (calState[i] == 0) sizes[n++] = calSize[i];
  if (n >= 5) {
    float typical = medianOf(sizes, n);
    artifactThreshold = ARTIFACT_X * typical;
    blinkThreshold = 0.5 * BLINK_X * typical;                // sizes are peak-to-peak; blinks measured from baseline
  }
}

void finishCalibration() {
  setThresholdsFromEngaged();

  int clean[N_STATES] = {};
  float meanF[N_STATES][N_BANDS] = {};
  for (int i = 0; i < nCal; i++) {
    if (calSize[i] > artifactThreshold) continue;
    clean[calState[i]]++;
    for (int b = 0; b < N_BANDS; b++) meanF[calState[i]][b] += calFeat[i][b];
  }
  Serial.println();
  Serial.println("=== CALIBRATION RESULTS ===");
  for (int s = 0; s < N_STATES; s++) {
    Serial.print(STATE_NAMES[s]);
    Serial.print(": ");
    Serial.print(clean[s]);
    Serial.println(" clean 2-s windows");
    if (clean[s] > 0) for (int b = 0; b < N_BANDS; b++) meanF[s][b] /= clean[s];
  }

  if (fitModel(true)) {                                       // held-out check
    int correct = 0, total = 0;
    for (int i = 0; i < nCal; i++) {
      if (calSize[i] > artifactThreshold || calHalf[i] != 1) continue;
      int pred = (engagedProb(calFeat[i]) >= 0.5) ? 0 : 1;
      if (pred == calState[i]) correct++;
      total++;
    }
    if (total > 0) {
      Serial.print("Held-out accuracy (trained on 1st half of each block, tested on 2nd half): ");
      Serial.print(100.0 * correct / total, 0);
      Serial.println("%  (chance = 50%)");
    }
  }
  if (clean[0] > 0 && clean[1] > 0) {
    Serial.print("Alpha power, zoned out vs. engaged: x");
    Serial.println(pow(10, meanF[1][2] - meanF[0][2]), 2);
    Serial.print("Theta power, zoned out vs. engaged: x");
    Serial.println(pow(10, meanF[1][1] - meanF[0][1]), 2);
  }

  if (nCalBlinks >= 3) normalBlinkMs = medianOf(calBlinkMs, nCalBlinks);
  longBlinkMs = max(LONG_BLINK_MIN_MS, LONG_BLINK_FACTOR * normalBlinkMs);
  Serial.print("Blinks measured while engaged: ");
  Serial.print(nCalBlinks);
  Serial.print("   normal blink length: ");
  Serial.print(normalBlinkMs, 0);
  Serial.print(" ms   (long blink = over ");
  Serial.print(longBlinkMs, 0);
  Serial.println(" ms)");

  if (fitModel(false)) {
    calibrated = true;
    Serial.println("Calibration done. Monitoring...  (r + Enter = recalibrate, s + Enter = summary)");
    monitorStart = nowSeconds();
    setStatus(ST_OK);
  } else {
    Serial.println("Not enough clean data - sit stiller and type r + Enter to try again.");
  }
}

// ------------------------------------------------------------------ alarm
void setStatus(Status s) {
  if (s == status) return;
  Status prev = status;
  status = s;
  bool alarm = (s == ST_LAPSE || s == ST_DROWSY);
  digitalWrite(LED_BUILTIN, alarm ? HIGH : LOW);
  if (alarm) tone(BUZZER_PIN, 2000, 300); else noTone(BUZZER_PIN);
  if (s == ST_NONE) return;
  Serial.print("[");
  Serial.print(nowSeconds(), 1);
  Serial.print(" s] >>> ");
  if (s == ST_LAPSE && prev != ST_LAPSE) { nLapses++; lapseStart = nowSeconds(); }
  if (prev == ST_LAPSE && s != ST_LAPSE) {
    float len = nowSeconds() - lapseStart;
    totalLapseSec += len;
    if (len > longestLapseSec) longestLapseSec = len;
  }
  if (s == ST_OK) {
    Serial.print("OK");
    if (prev == ST_LAPSE) { Serial.print("   (lapse lasted "); Serial.print(nowSeconds() - lapseStart, 1); Serial.print(" s)"); }
    Serial.println();
  }
  else if (s == ST_LAPSE) { Serial.print("ATTENTION LAPSE #"); Serial.println(nLapses); }
  else {
    Serial.print("DROWSY");
    if (nowSeconds() - lastClosureTime < 3.0) {
      Serial.print(" (eyes closed ");
      Serial.print(lastClosureMs / 1000.0, 1);
      Serial.println(" s)");
    } else {
      Serial.println(" (long blinks)");
    }
  }
}

// ------------------------------------------------------------------ decisions (every 0.5 s)
void decide() {
  float feat[N_BANDS];
  float size = analyzeWindow(feat);
  float t = nowSeconds();

  if (phase < N_PHASES) {                                     // calibrating: store usable windows
    const Phase& ph = PHASES[phase];
    long blockLen = (long)ph.seconds * SPS;
    if (ph.state >= 0 && phaseSamples >= (long)SKIP_S * SPS && nCal < MAX_CAL) {
      for (int b = 0; b < N_BANDS; b++) calFeat[nCal][b] = feat[b];
      calSize[nCal] = size;
      calState[nCal] = ph.state;
      calHalf[nCal] = (phaseSamples < blockLen / 2 + (long)SKIP_S * SPS / 2) ? 0 : 1;
      nCal++;
      // After 15 s of ENGAGED, set provisional thresholds so normal blinks can be timed.
      if (ph.state == 0 && blinkThreshold <= 0 && phaseSamples >= 15L * SPS) setThresholdsFromEngaged();
    }
    return;
  }
  if (!calibrated) return;

  bool artifact = size > artifactThreshold;
  if (!artifact) {
    float p = engagedProb(feat);
    attention = SMOOTH * attention + (1.0 - SMOOTH) * p;
  }
  // Time below/above the thresholds (blink windows keep the last score rather than resetting).
  if (attention < LAPSE_PROB) { lowSeconds += 0.5; highSeconds = 0; }
  else if (attention > RECOVER_PROB) { highSeconds += 0.5; lowSeconds = 0; }
  else { highSeconds = 0; }

  int longRecent = countSince(longBlinkTimes, nLongTimes, t - 60.0);
  bool drowsy = USE_BLINK_ALERTS && ((t - lastClosureTime < 3.0) || longRecent >= LONG_BLINKS_LIMIT);
  attentionSum += attention;
  attentionCount++;

  if (drowsy) setStatus(ST_DROWSY);
  else if (lowSeconds >= LAPSE_SECONDS) setStatus(ST_LAPSE);
  else if (status == ST_DROWSY) setStatus(lowSeconds > 0 ? ST_LAPSE : ST_OK);
  else if (status == ST_LAPSE && highSeconds >= 2.0) setStatus(ST_OK);

  if (PRINT_STATUS) {
    Serial.print("attention:");
    Serial.print(attention, 2);
    Serial.print("  |");
    int bars = (int)(attention * 20 + 0.5);
    for (int i = 0; i < 20; i++) Serial.print(i < bars ? '#' : (i == (int)(LAPSE_PROB * 20) ? ':' : '.'));
    Serial.print("|");
    if (USE_BLINK_ALERTS) {
      Serial.print("  blinks/min:");
      Serial.print(countSince(blinkTimes, nBlinkTimes, t - 60.0));
      Serial.print("  long blinks/min:");
      Serial.print(longRecent);
    }
    if (artifact) Serial.print("  (blink - skipped)");
    Serial.print("  -> ");
    Serial.println(status == ST_LAPSE ? "LAPSE" : status == ST_DROWSY ? "DROWSY" : "OK");
  }
}

// ------------------------------------------------------------------ session summary
void printSummary() {
  if (!calibrated) { Serial.println("Not calibrated yet."); return; }
  float now = nowSeconds();
  float total = totalLapseSec + (status == ST_LAPSE ? now - lapseStart : 0);
  float mins = (now - monitorStart) / 60.0;
  Serial.println();
  Serial.println("=== SESSION SUMMARY ===");
  Serial.print("Monitored: "); Serial.print(mins, 1); Serial.println(" min");
  Serial.print("Attention lapses: "); Serial.print(nLapses);
  if (mins > 0) { Serial.print("  ("); Serial.print(nLapses / mins, 1); Serial.print(" per min)"); }
  Serial.println();
  Serial.print("Time in lapse: "); Serial.print(total, 1); Serial.print(" s  (");
  Serial.print(mins > 0 ? 100.0 * total / (mins * 60.0) : 0, 0); Serial.println("% of the session)");
  if (nLapses > 0) {
    Serial.print("Average lapse: "); Serial.print(total / nLapses, 1);
    Serial.print(" s   longest: "); Serial.print(max(longestLapseSec, status == ST_LAPSE ? now - lapseStart : 0), 1); Serial.println(" s");
  }
  Serial.print("Average attention score: ");
  Serial.println(attentionCount > 0 ? attentionSum / attentionCount : 0, 2);
  Serial.println();
}

// ------------------------------------------------------------------ phase timing
void advancePhase() {
  if (phase >= N_PHASES) return;
  phaseSamples++;
  const Phase& ph = PHASES[phase];
  long len = (long)ph.seconds * SPS;
  if (ph.state < 0 && phaseSamples % SPS == 0 && phaseSamples < len) {
    Serial.print("  starting in ");
    Serial.println(ph.seconds - phaseSamples / SPS);
  }
  if (ph.state >= 0 && phaseSamples % (5L * SPS) == 0 && phaseSamples < len) {  // progress every 5 s
    Serial.print("  recording... ");
    Serial.print(ph.seconds - phaseSamples / SPS);
    Serial.println(" s left");
  }
  if (phaseSamples >= len) {
    phase++;
    phaseSamples = 0;
    if (phase < N_PHASES) Serial.println(PHASES[phase].msg);
    else finishCalibration();
  }
}

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
  analogReadResolution(14);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  for (int k = 0; k < WIN; k++) {
    hann[k] = 0.5 - 0.5 * cos(2.0 * PI * k / (WIN - 1));
    buf[k] = 0;
  }
  for (int k = 0; k < MA_LEN; k++) maBuf[k] = 0;
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 15000) {}
  delay(500);
  Serial.println("Vigilance monitor: attention lapse detection");
  Serial.println("(r + Enter = restart calibration, s + Enter = session summary)");
  nextSampleUs = micros();
  startCalibration();
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 's' || c == 'S') printSummary();
    if (c == 'r' || c == 'R') startCalibration();
  }
  unsigned long now = micros();
  if ((long)(now - nextSampleUs) >= 0) {
    nextSampleUs += SAMPLE_US;
    float x = analogRead(EEG_PIN);
    buf[head] = x;
    head = (head + 1) % WIN;
    totalSamples++;
    sinceDecision++;
    trackBlinks(x);
    advancePhase();
    if (totalSamples >= WIN && sinceDecision >= STEP) {
      sinceDecision = 0;
      decide();
    }
  }
}