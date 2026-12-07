package uz.har.sensor;

import java.util.ArrayList;
import java.util.List;

/**
 * Telefon signalini UCI ko'rinishiga keltirish – src/phone.py StreamProcessor ning aynan nusxasi.
 * Model shu zanjirdan o'tgan ma'lumotda o'qitilgan, shuning uchun har bir qadam bir xil bo'lishi shart:
 * 50 Hz qayta namunalash → o'qlar/birliklar → median(3) → 20 Hz Butterworth → gravitatsiya 0,3 Hz →
 * oyna 128, qadam 64. Xom namunalar Python'dagidek 30 talik bo'laklarda qayta ishlanadi.
 * Android'ga bog'liq emas: noutbukda ham sinash mumkin.
 */
public final class Pipeline {
    public static final int WIN = 128, STEP = 64, CHUNK = 30;
    static final double DT = 20.0, G = 9.80665;
    static final double[][] REMAP = {{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}};

    private final double[][] R;
    private final double[] sosN, ziN, sosG, ziG;

    // holat
    private boolean hasPrev = false;
    private double prevT, nextT;
    private final double[] prevV = new double[6];
    private double[][] medTail = null;
    private double[][][] zN = null, zG = null;      // [bo'lim][2][kanal]
    private final float[][] buf = new float[WIN * 4][];
    private int bufLen = 0, since = 0;
    private final List<double[]> pending = new ArrayList<>();

    public Pipeline(double[][] rotation, HarModel m) {
        R = rotation != null ? rotation : REMAP;
        sosN = m.sosNoise; ziN = m.ziNoise; sosG = m.sosGrav; ziG = m.ziGrav;
    }

    /** Bitta xom namuna: t_ms, ax, ay, az (m/s²), gx, gy, gz (°/s). Tayyor oynalar (128×9) qaytadi. */
    public List<float[][]> push(double[] row) {
        pending.add(row);
        if (pending.size() < CHUNK) return java.util.Collections.emptyList();
        List<float[][]> w = process(pending);
        pending.clear();
        return w;
    }

    private List<float[][]> process(List<double[]> raw) {
        // 1) qayta namunalash
        List<double[]> x = new ArrayList<>();
        for (double[] r : raw) {
            double ti = r[0];
            if (!hasPrev || ti - prevT > 300 || ti < prevT) {
                hasPrev = true; prevT = ti; nextT = ti;
                System.arraycopy(r, 1, prevV, 0, 6);
            }
            while (nextT <= ti) {
                double a = ti == prevT ? 0.0 : (nextT - prevT) / (ti - prevT);
                double[] v = new double[6];
                for (int k = 0; k < 6; k++) v[k] = prevV[k] + a * (r[k + 1] - prevV[k]);
                x.add(v);
                nextT += DT;
            }
            prevT = ti;
            System.arraycopy(r, 1, prevV, 0, 6);
        }
        List<float[][]> out = new ArrayList<>();
        int n = x.size();
        if (n == 0) return out;

        // 2) o'qlar va birliklar
        double[][] y = new double[n][6];
        for (int i = 0; i < n; i++) {
            double[] v = x.get(i);
            for (int a = 0; a < 3; a++) {
                double s1 = 0, s2 = 0;
                for (int b = 0; b < 3; b++) {
                    s1 += R[a][b] * v[b];
                    s2 += R[a][b] * Math.toRadians(v[3 + b]);
                }
                y[i][a] = s1 / G;
                y[i][3 + a] = s2;
            }
        }

        // 3) median filtr (3), oldingi namunalar bilan uzluksiz
        int tl = medTail == null ? 0 : medTail.length;
        double[][] ext = new double[tl + n][];
        for (int i = 0; i < tl; i++) ext[i] = medTail[i];
        for (int i = 0; i < n; i++) ext[tl + i] = y[i];
        int m = ext.length;
        double[][] med = new double[m][6];
        if (m < 3) {
            for (int i = 0; i < m; i++) med[i] = ext[i].clone();
        } else {
            for (int i = 0; i < m; i++)
                for (int c = 0; c < 6; c++) {
                    double a = i > 0 ? ext[i - 1][c] : 0, b = ext[i][c], d = i + 1 < m ? ext[i + 1][c] : 0;
                    med[i][c] = Math.max(Math.min(a, b), Math.min(Math.max(a, b), d));
                }
            if (medTail == null) med[0] = ext[0].clone();
            med[m - 1] = ext[m - 1].clone();
        }
        medTail = new double[Math.min(2, m)][];
        for (int i = 0; i < medTail.length; i++) medTail[i] = ext[m - medTail.length + i];

        // 4) Butterworth filtrlar
        double[][] f = new double[n][6];
        for (int i = 0; i < n; i++) f[i] = med[tl + i].clone();
        if (zN == null) zN = initZ(sosN, ziN, f[0], 6);
        sosfilt(sosN, zN, f, 6);
        double[][] total = new double[n][3];
        for (int i = 0; i < n; i++) System.arraycopy(f[i], 0, total[i], 0, 3);
        double[][] grav = new double[n][3];
        for (int i = 0; i < n; i++) grav[i] = total[i].clone();
        if (zG == null) zG = initZ(sosG, ziG, total[0], 3);
        sosfilt(sosG, zG, grav, 3);

        // 5) qatorlar: body_acc, body_gyro, total_acc → bufer → oynalar
        for (int i = 0; i < n; i++) {
            float[] r = new float[9];
            for (int k = 0; k < 3; k++) {
                r[k] = (float) (total[i][k] - grav[i][k]);
                r[3 + k] = (float) f[i][3 + k];
                r[6 + k] = (float) total[i][k];
            }
            if (bufLen == buf.length) {
                System.arraycopy(buf, 1, buf, 0, buf.length - 1);
                bufLen--;
            }
            buf[bufLen++] = r;
        }
        since += n;
        while (since >= STEP && bufLen >= WIN) {
            int end = bufLen - (since - STEP);
            if (end >= WIN) {
                float[][] w = new float[WIN][];
                for (int i = 0; i < WIN; i++) w[i] = buf[end - WIN + i];
                out.add(w);
            }
            since -= STEP;
        }
        return out;
    }

    private static double[][][] initZ(double[] sos, double[] zi, double[] x0, int ch) {
        int ns = sos.length / 6;
        double[][][] z = new double[ns][2][ch];
        for (int s = 0; s < ns; s++)
            for (int k = 0; k < 2; k++)
                for (int c = 0; c < ch; c++) z[s][k][c] = zi[s * 2 + k] * x0[c];
        return z;
    }

    /** scipy.signal.sosfilt (Direct Form II transposed), joyida, holat saqlanadi. */
    private static void sosfilt(double[] sos, double[][][] z, double[][] x, int ch) {
        int ns = sos.length / 6;
        for (double[] row : x)
            for (int c = 0; c < ch; c++) {
                double v = row[c];
                for (int s = 0; s < ns; s++) {
                    double b0 = sos[s * 6], b1 = sos[s * 6 + 1], b2 = sos[s * 6 + 2];
                    double a1 = sos[s * 6 + 4], a2 = sos[s * 6 + 5];
                    double out = b0 * v + z[s][0][c];
                    z[s][0][c] = b1 * v - a1 * out + z[s][1][c];
                    z[s][1][c] = b2 * v - a2 * out;
                    v = out;
                }
                row[c] = v;
            }
    }

    // ---------------- Kalibrlash ----------------

    /** Natija: rotation (3×3) va og'ish burchagi (gradus). */
    public static final class Calib {
        public final double[][] rotation;
        public final double tiltDeg;
        Calib(double[][] r, double t) { rotation = r; tiltDeg = t; }
    }

    /** Tik turgan holatdagi xom tezlanishlar (m/s², telefon o'qlarida) → kalibrlash. */
    public static Calib calibrate(List<double[]> acc, double[] uciStandG) {
        double[] mean = new double[3];
        for (double[] a : acc) for (int k = 0; k < 3; k++) mean[k] += a[k] / acc.size();
        double[] g = mul(REMAP, mean);
        for (int k = 0; k < 3; k++) g[k] /= G;
        double[] u = uciStandG;
        double cos = dot(g, u) / (norm(g) * norm(u));
        double tilt = Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, cos))));
        return new Calib(matmul(rotationBetween(g, u), REMAP), tilt);
    }

    static double[][] rotationBetween(double[] a0, double[] b0) {
        double[] a = scale(a0, 1 / norm(a0)), b = scale(b0, 1 / norm(b0));
        double[] v = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        double c = dot(a, b);
        if (c < -0.9999) {
            double[] p = Math.abs(a[0]) < 0.9 ? new double[]{1, 0, 0} : new double[]{0, 1, 0};
            double[] ax = {a[1] * p[2] - a[2] * p[1], a[2] * p[0] - a[0] * p[2], a[0] * p[1] - a[1] * p[0]};
            ax = scale(ax, 1 / norm(ax));
            double[][] r = new double[3][3];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) r[i][j] = 2 * ax[i] * ax[j] - (i == j ? 1 : 0);
            return r;
        }
        double[][] vx = {{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
        double[][] vx2 = matmul(vx, vx);
        double[][] r = new double[3][3];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) r[i][j] = (i == j ? 1 : 0) + vx[i][j] + vx2[i][j] / (1 + c);
        return r;
    }

    static double[][] matmul(double[][] a, double[][] b) {
        double[][] r = new double[3][3];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i][j] += a[i][k] * b[k][j];
        return r;
    }
    static double[] mul(double[][] m, double[] v) {
        double[] r = new double[3];
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) r[i] += m[i][k] * v[k];
        return r;
    }
    static double dot(double[] a, double[] b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    static double norm(double[] a) { return Math.sqrt(dot(a, a)); }
    static double[] scale(double[] a, double s) { return new double[]{a[0] * s, a[1] * s, a[2] * s}; }
}
