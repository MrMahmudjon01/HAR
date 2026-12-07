package uz.har.sensor;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * 1D-CNN ni telefonning o'zida hisoblash (kutubxonasiz). Og'irliklar export_mobile.py yozgan
 * har_model.bin dan o'qiladi; BatchNorm konvolyutsiyaga oldindan qo'shilgan.
 * Arxitektura: conv(9→w,5)+ReLU → conv(w→w,5)+ReLU → maxpool(2) → conv(w→2w,3)+ReLU → GAP → linear(2w→K).
 */
public final class HarModel {
    public static final String[] ALL_CLASSES = {"Yurish", "Yugurish", "Zinadan chiqish", "Zinadan tushish",
            "O‘tirish", "Turish", "Yotish", "Velosiped"};

    public final int K, width;
    public final int[] classIds;
    public final double[] sosNoise, ziNoise, sosGrav, ziGrav, uciStandG;
    private final float[] mean, std, w1, b1, w2, b2, w3, b3, wf, bf;

    public HarModel(InputStream in) throws IOException {
        byte[] all = readAll(in);
        ByteBuffer bb = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN);
        if (bb.getInt() != 0x48415233) throw new IOException("har_model.bin: noto‘g‘ri fayl");
        if (bb.getInt() != 1) throw new IOException("har_model.bin: versiya mos emas");
        K = bb.getInt();
        width = bb.getInt();
        classIds = new int[K];
        for (int i = 0; i < K; i++) classIds[i] = bb.getInt();
        mean = f(bb, 9); std = f(bb, 9);
        sosNoise = d(bb, 12); ziNoise = d(bb, 4); sosGrav = d(bb, 12); ziGrav = d(bb, 4); uciStandG = d(bb, 3);  // butter(3) = 2 bo‘lim
        int w = width;
        w1 = f(bb, w * 9 * 5); b1 = f(bb, w);
        w2 = f(bb, w * w * 5); b2 = f(bb, w);
        w3 = f(bb, 2 * w * w * 3); b3 = f(bb, 2 * w);
        wf = f(bb, K * 2 * w); bf = f(bb, K);
        if (bb.remaining() != 0) throw new IOException("har_model.bin: hajm mos emas");
    }

    public String className(int k) { return ALL_CLASSES[classIds[k]]; }

    /** Oxirgi predict() oynasining shaxsiy belgisi: normallangan ichki vektor (2w) + 1,5 × gravitatsiya yo'nalishi (3).
     *  Faqat predict() chaqirgan oqimdan o'qilsin. */
    public float[] lastFeature;
    public static final float GRAV_WEIGHT = 1.5f;

    /** window: [128][9] (UCI tartibi, normallashtirilmagan) → ehtimolliklar [K]. */
    public float[] predict(float[][] window) {
        int T = window.length, w = width;
        float[] x = new float[9 * T];                       // [kanal][vaqt]
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 9; c++) x[c * T + t] = (window[t][c] - mean[c]) / std[c];
        float[] h1 = conv(x, 9, T, w1, b1, w, 5);
        float[] h2 = conv(h1, w, T, w2, b2, w, 5);
        int T2 = T / 2;
        float[] p = new float[w * T2];
        for (int c = 0; c < w; c++)
            for (int t = 0; t < T2; t++) p[c * T2 + t] = Math.max(h2[c * T + 2 * t], h2[c * T + 2 * t + 1]);
        float[] h3 = conv(p, w, T2, w3, b3, 2 * w, 3);
        float[] g = new float[2 * w];
        for (int c = 0; c < 2 * w; c++) {
            float s = 0;
            for (int t = 0; t < T2; t++) s += h3[c * T2 + t];
            g[c] = s / T2;
        }
        float[] feat = new float[2 * w + 3];
        double n = 1e-8, gn = 1e-8;
        for (int c = 0; c < 2 * w; c++) n += g[c] * g[c];
        n = Math.sqrt(n);
        for (int c = 0; c < 2 * w; c++) feat[c] = (float) (g[c] / n);
        double[] gr = new double[3];
        for (int t = 0; t < T; t++) for (int q = 0; q < 3; q++) gr[q] += window[t][6 + q];
        for (int q = 0; q < 3; q++) gn += gr[q] * gr[q];
        gn = Math.sqrt(gn);
        for (int q = 0; q < 3; q++) feat[2 * w + q] = (float) (GRAV_WEIGHT * gr[q] / gn);
        lastFeature = feat;
        float[] z = new float[K];
        float mx = -Float.MAX_VALUE;
        for (int k = 0; k < K; k++) {
            float s = bf[k];
            for (int c = 0; c < 2 * w; c++) s += wf[k * 2 * w + c] * g[c];
            z[k] = s;
            mx = Math.max(mx, s);
        }
        float sum = 0;
        for (int k = 0; k < K; k++) { z[k] = (float) Math.exp(z[k] - mx); sum += z[k]; }
        for (int k = 0; k < K; k++) z[k] /= sum;
        return z;
    }

    /** Conv1d (padding = k/2) + ReLU. in: [cin][T], W: [cout][cin][k]. */
    private static float[] conv(float[] in, int cin, int T, float[] W, float[] b, int cout, int k) {
        float[] out = new float[cout * T];
        int pad = k / 2;
        for (int o = 0; o < cout; o++) {
            int ob = o * T;
            for (int t = 0; t < T; t++) out[ob + t] = b[o];
            for (int i = 0; i < cin; i++) {
                int ib = i * T, wb = (o * cin + i) * k;
                for (int j = 0; j < k; j++) {
                    float wv = W[wb + j];
                    int sh = j - pad;
                    int t0 = Math.max(0, -sh), t1 = Math.min(T, T - sh);
                    for (int t = t0; t < t1; t++) out[ob + t] += wv * in[ib + t + sh];
                }
            }
            for (int t = 0; t < T; t++) if (out[ob + t] < 0) out[ob + t] = 0;
        }
        return out;
    }

    private static float[] f(ByteBuffer bb, int n) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = bb.getFloat();
        return a;
    }
    private static double[] d(ByteBuffer bb, int n) {
        double[] a = new double[n];
        for (int i = 0; i < n; i++) a[i] = bb.getDouble();
        return a;
    }
    private static byte[] readAll(InputStream in) throws IOException {
        java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
        byte[] b = new byte[65536];
        int n;
        while ((n = in.read(b)) > 0) o.write(b, 0, n);
        in.close();
        return o.toByteArray();
    }
}
