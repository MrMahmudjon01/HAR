package uz.har.sensor;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Calendar;
import java.util.List;
import java.util.Locale;

/**
 * Kunlik harakat tarixi – telefonning o'zida (src/daylog.py ning Java nusxasi).
 * files/activity_log.csv: ts (unix s), cls (HarModel.ALL_CLASSES indeksi), conf.
 * Har bir yozuv 1,28 s vaqtni bildiradi (128 qadamli oyna, 50% ustma-ust, 50 Hz).
 */
public final class DayLog {
    public static final int N = HarModel.ALL_CLASSES.length;
    static final double STEP_S = 1.28, GAP_S = 4.0, ACTIVE_GOAL_S = 30 * 60;
    static final int SIT = 4;
    static final boolean[] ACTIVE = {true, true, true, true, false, false, false, true}; // yurish, yugurish, zina, velosiped
    static final String[][] PARTS = {{"Tun", "0", "6"}, {"Ertalab", "6", "12"}, {"Kunduzi", "12", "18"}, {"Kechqurun", "18", "24"}};

    private static DayLog inst;
    private final File file;
    private final List<double[]> rows = new ArrayList<>();   // {ts, cls, conf}

    public static synchronized DayLog get(Context c) {
        if (inst == null) inst = new DayLog(new File(c.getFilesDir(), "activity_log.csv"));
        return inst;
    }

    private DayLog(File f) {
        file = f;
        double since = dayStart(System.currentTimeMillis() / 1000.0) - 86400;   // xotirada: kecha va bugun
        if (f.exists()) {
            try (BufferedReader r = new BufferedReader(new FileReader(f))) {
                String l;
                while ((l = r.readLine()) != null) {
                    String[] s = l.split(",");
                    if (s.length < 3) continue;
                    try {
                        double ts = Double.parseDouble(s[0]);
                        if (ts >= since) rows.add(new double[]{ts, Integer.parseInt(s[1]), Double.parseDouble(s[2])});
                    } catch (NumberFormatException ignored) {}
                }
            } catch (IOException ignored) {}
        }
    }

    public synchronized void add(int cls, double conf) {
        double ts = System.currentTimeMillis() / 1000.0;
        rows.add(new double[]{ts, cls, conf});
        try (FileWriter w = new FileWriter(file, true)) {
            w.write(String.format(Locale.US, "%.2f,%d,%.3f\n", ts, cls, conf));
        } catch (IOException ignored) {}
    }

    static double dayStart(double ts) {
        Calendar c = Calendar.getInstance();
        c.setTimeInMillis((long) (ts * 1000));
        c.set(Calendar.HOUR_OF_DAY, 0); c.set(Calendar.MINUTE, 0); c.set(Calendar.SECOND, 0); c.set(Calendar.MILLISECOND, 0);
        return c.getTimeInMillis() / 1000.0;
    }

    public JSONObject summary() {
        double now = System.currentTimeMillis() / 1000.0, start = dayStart(now), end = start + 86400;
        List<double[]> rs = new ArrayList<>();
        synchronized (this) {
            for (double[] r : rows) if (r[0] >= start && r[0] < end) rs.add(r);
        }
        double[] totals = new double[N];
        double[][] hourly = new double[24][N];
        for (double[] r : rs) {
            int c = (int) r[1];
            totals[c] += STEP_S;
            hourly[Math.min(23, (int) ((r[0] - start) / 3600))][c] += STEP_S;
        }

        // segmentlar: ketma-ket bir xil sinf, uzilish ≤ GAP_S
        List<double[]> segs = new ArrayList<>();
        for (double[] r : rs) {
            double t0 = r[0] - STEP_S;
            double[] last = segs.isEmpty() ? null : segs.get(segs.size() - 1);
            if (last != null && last[2] == r[1] && t0 - last[1] <= GAP_S) last[1] = r[0];
            else segs.add(new double[]{t0, r[0], r[1]});
        }
        // qisqa "chaqnashlar"ni (≤ 2 oyna) ikki tomonidagi bir xil sinfga qo'shish
        List<double[]> merged = new ArrayList<>();
        for (double[] s : segs) {
            int m = merged.size();
            if (m >= 2 && merged.get(m - 1)[1] - merged.get(m - 1)[0] <= 2 * STEP_S + 0.01
                    && merged.get(m - 2)[2] == s[2] && s[0] - merged.get(m - 2)[1] <= GAP_S + 3 * STEP_S) {
                merged.remove(m - 1);
                merged.get(m - 2)[1] = s[1];
            } else if (m > 0 && merged.get(m - 1)[2] == s[2] && s[0] - merged.get(m - 1)[1] <= GAP_S) {
                merged.get(m - 1)[1] = s[1];
            } else merged.add(s.clone());
        }
        double[] longest = new double[N];
        for (double[] s : merged) longest[(int) s[2]] = Math.max(longest[(int) s[2]], s[1] - s[0]);

        try {
            JSONObject o = new JSONObject();
            JSONObject current = null;
            if (!merged.isEmpty() && now - merged.get(merged.size() - 1)[1] <= 5) {
                double[] s = merged.get(merged.size() - 1);
                current = new JSONObject().put("cls", (int) s[2]).put("since_s", s[1] - s[0]);
            }
            JSONArray parts = new JSONArray();
            double bestAct = 0;
            String bestName = null, bestRange = null;
            for (String[] p : PARTS) {
                int h0 = Integer.parseInt(p[1]), h1 = Integer.parseInt(p[2]);
                double[] t = new double[N];
                double tot = 0, act = 0;
                int dom = -1;
                for (int hh = h0; hh < h1; hh++) for (int c = 0; c < N; c++) t[c] += hourly[hh][c];
                for (int c = 0; c < N; c++) {
                    tot += t[c];
                    if (ACTIVE[c]) act += t[c];
                    if (t[c] > 0 && (dom < 0 || t[c] > t[dom])) dom = c;
                }
                String range = String.format(Locale.US, "%02d:00–%02d:00", h0, h1 % 24);
                if (act > bestAct) { bestAct = act; bestName = p[0]; bestRange = range; }
                JSONObject po = new JSONObject().put("name", p[0]).put("range", range)
                        .put("totals", ja(t)).put("total", tot);
                po.put("dominant", dom < 0 ? JSONObject.NULL : dom);
                parts.put(po);
            }
            double active = 0, tracked = 0;
            for (int c = 0; c < N; c++) { tracked += totals[c]; if (ACTIVE[c]) active += totals[c]; }

            JSONArray hj = new JSONArray();
            for (double[] hr : hourly) hj.put(ja(hr));
            JSONArray sj = new JSONArray();
            for (int i = Math.max(0, merged.size() - 600); i < merged.size(); i++) {
                double[] s = merged.get(i);
                sj.put(new JSONArray().put(s[0] - start).put(s[1] - start).put((int) s[2]));
            }

            // xulosa
            JSONArray ins = new JSONArray();
            if (tracked == 0) ins.put("Bugun hali ma’lumot yo‘q. «Boshlash»ni bosing.");
            else {
                if (active >= ACTIVE_GOAL_S) ins.put("Bugungi faol harakat maqsadi bajarildi: " + Ui.dur(active) + " (maqsad 30 daq) ✓");
                else ins.put("Faol harakat: " + Ui.dur(active) + ", kunlik 30 daqiqalik maqsadning "
                        + Math.min(100, Math.round(active / ACTIVE_GOAL_S * 100)) + "%.");
                if (current != null && current.getInt("cls") == SIT && current.getDouble("since_s") >= 45 * 60)
                    ins.put("Siz " + Ui.dur(current.getDouble("since_s")) + " dan beri o‘tiribsiz: turib biroz yurish tavsiya etiladi.");
                else if (longest[SIT] >= 30 * 60)
                    ins.put("Eng uzun uzluksiz o‘tirish: " + Ui.dur(longest[SIT]) + ". Har 30–60 daqiqada qisqa tanaffus qiling.");
                if (bestName != null) ins.put("Eng faol vaqtingiz: " + bestName.toLowerCase() + " (" + bestRange + ").");
                int top = 0;
                for (int c = 1; c < N; c++) if (totals[c] > totals[top]) top = c;
                ins.put("Bugun eng ko‘p: " + HarModel.ALL_CLASSES[top].toLowerCase() + ", " + Ui.dur(totals[top]) + ".");
            }

            java.text.SimpleDateFormat hm = new java.text.SimpleDateFormat("HH:mm", Locale.US);
            o.put("totals", ja(totals)).put("tracked_s", tracked).put("active_s", active)
                    .put("active_goal_s", ACTIVE_GOAL_S).put("hourly", hj).put("parts", parts)
                    .put("segments", sj).put("longest", ja(longest))
                    .put("current", current == null ? JSONObject.NULL : current)
                    .put("first", rs.isEmpty() ? JSONObject.NULL : hm.format(new java.util.Date((long) (rs.get(0)[0] * 1000))))
                    .put("last", rs.isEmpty() ? JSONObject.NULL : hm.format(new java.util.Date((long) (rs.get(rs.size() - 1)[0] * 1000))))
                    .put("now_s", now - start).put("insights", ins);
            return o;
        } catch (org.json.JSONException e) {
            return new JSONObject();
        }
    }

    private static JSONArray ja(double[] a) throws org.json.JSONException {
        JSONArray r = new JSONArray();
        for (double v : a) r.put(Math.round(v * 10) / 10.0);
        return r;
    }
}
