import uz.har.sensor.HarModel;
import uz.har.sensor.Pipeline;
import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Java zanjiri + model natijasini Python etaloni bilan solishtirish (noutbukda). */
public class TestMain {
    static double[][] csv(String p) throws IOException {
        List<double[]> r = new ArrayList<>();
        for (String l : Files.readAllLines(Paths.get(p))) {
            String[] s = l.split(",");
            double[] v = new double[s.length];
            for (int i = 0; i < s.length; i++) v[i] = Double.parseDouble(s[i]);
            r.add(v);
        }
        return r.toArray(new double[0][]);
    }
    public static void main(String[] a) throws Exception {
        HarModel m = new HarModel(new FileInputStream("res/raw/har_model.bin"));
        double[][] stream = csv("test/stream.csv"), R = csv("test/calib.csv"), exp = csv("test/expected.csv");
        List<double[]> stand = new ArrayList<>();
        for (int i = 0; i < 400; i++) stand.add(new double[]{stream[i][1], stream[i][2], stream[i][3]});
        Pipeline.Calib c = Pipeline.calibrate(stand, m.uciStandG);
        double dR = 0;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) dR = Math.max(dR, Math.abs(c.rotation[i][j] - R[i][j]));
        Pipeline p = new Pipeline(c.rotation, m);
        List<float[][]> wins = new ArrayList<>();
        for (double[] row : stream) wins.addAll(p.push(row));
        System.out.printf("Kalibrlash farqi: %.2e (og‘ish %.1f°)%n", dR, c.tiltDeg);
        System.out.printf("Oynalar: Java %d, Python %d%n", wins.size(), exp.length);
        int n = Math.min(wins.size(), exp.length), agree = 0;
        double dSig = 0, dProb = 0;
        long t0 = System.nanoTime();
        for (int k = 0; k < n; k++) {
            float[][] w = wins.get(k);
            for (int ch = 0; ch < 9; ch++) dSig = Math.max(dSig, Math.abs(w[127][ch] - exp[k][ch]));
            float[] pr = m.predict(w);
            int aj = 0, ap = 0;
            for (int q = 0; q < m.K; q++) {
                dProb = Math.max(dProb, Math.abs(pr[q] - exp[k][9 + q]));
                if (pr[q] > pr[aj]) aj = q;
                if (exp[k][9 + q] > exp[k][9 + ap]) ap = q;
            }
            if (aj == ap) agree++;
        }
        double ms = (System.nanoTime() - t0) / 1e6 / n;
        System.out.printf("Signal maks. farqi: %.2e | ehtimollik maks. farqi: %.2e | bir xil javob: %d/%d%n", dSig, dProb, agree, n);
        System.out.printf("Bitta oyna (noutbuk, Java): %.2f ms | sinflar: %d, kenglik %d%n", ms, m.K, m.width);
    }
}
