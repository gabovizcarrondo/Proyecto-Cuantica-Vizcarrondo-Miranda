// Proyecto - Simulacion del orbital 2s del atomo de Hidrogeno
// Fase Cuantica: Radius (r = 0..15 con prob del grafico 2s) y Orbpos (theta = 0..359 uniforme)

namespace HydrogenOrbital {

    import Std.Intrinsic.*;
    import Std.Canon.*;
    import Std.Math.*;
    import Std.Convert.*;
    import Std.Arrays.*;
    import Std.Measurement.*;
    import Std.StatePreparation.*;

    // Probabilidades del orbital 2s segun la tabla del grafico.
    // Indice = r (0..15), valor = probabilidad.
    function RadiusProbabilities() : Double[] {
        return [
            0.000,  // r = 0
            0.050,  // r = 1
            0.000,  // r = 2 (nodo del 2s)
            0.065,  // r = 3
            0.150,  // r = 4
            0.200,  // r = 5 (pico principal)
            0.180,  // r = 6
            0.144,  // r = 7
            0.104,  // r = 8
            0.064,  // r = 9
            0.030,  // r = 10
            0.007,  // r = 11
            0.003,  // r = 12
            0.002,  // r = 13
            0.001,  // r = 14
            0.000   // r = 15
        ];
    }

    // Invierte los bits de i usando n bits (little-endian <-> big-endian).
    function BitReverse(i : Int, n : Int) : Int {
        mutable result = 0;
        mutable x = i;
        for _ in 0..n - 1 {
            set result = (result <<< 1) ||| (x &&& 1);
            set x = x >>> 1;
        }
        return result;
    }

    // Amplitudes sqrt(p_i) ya reordenadas por bit-reverse (se calculan una sola vez).
    // PreparePureStateD usa big-endian y ResultArrayAsInt little-endian.
    function RadiusAmplitudes() : Double[] {
        let probs = RadiusProbabilities();
        mutable reordered = [0.0, size = 16];
        for i in 0..15 {
            set reordered w/= BitReverse(i, 4) <- probs[i];
        }
        return Mapped(Sqrt, reordered);
    }

    operation RadiusFromAmplitudes(amplitudes : Double[]) : Int {
        use qubits = Qubit[4];
        PreparePureStateD(amplitudes, qubits);
        return ResultArrayAsInt(MResetEachZ(qubits));
    }

    // Devuelve el radio r en {0,...,15} con la distribucion de la tabla 2s.
    // Usa 4 qubits (2^4 = 16 estados) y PreparePureStateD con amplitudes sqrt(p_i).
    operation Radius() : Int {
        return RadiusFromAmplitudes(RadiusAmplitudes());
    }

    // Devuelve un angulo theta en {0,...,359} uniformemente aleatorio.
    // 9 qubits en superposicion uniforme (Hadamard) -> 512 resultados equiprobables.
    // Si el valor medido es >= 360 se descarta y se repite (muestreo por rechazo),
    // lo que deja exactamente 360 resultados con la misma probabilidad 1/360.
    operation Orbpos() : Int {
        use qubits = Qubit[9];
        mutable theta = 512;
        repeat {
            ApplyToEach(H, qubits);
            set theta = ResultArrayAsInt(MResetEachZ(qubits));
        } until theta < 360;
        return theta;
    }

    // Version por lotes: n pares (r, theta) en una sola llamada desde Python.
    operation Points(n : Int) : (Int, Int)[] {
        let amplitudes = RadiusAmplitudes();
        mutable out = [];
        for _ in 1..n {
            set out += [(RadiusFromAmplitudes(amplitudes), Orbpos())];
        }
        return out;
    }

    // Versiones por lotes: n llamadas a Radius / Orbpos en una sola llamada desde Python.
    operation RadiusBatch(n : Int) : Int[] {
        let amplitudes = RadiusAmplitudes();
        mutable out = [];
        for _ in 1..n {
            set out += [RadiusFromAmplitudes(amplitudes)];
        }
        return out;
    }

    operation OrbposBatch(n : Int) : Int[] {
        mutable out = [];
        for _ in 1..n {
            set out += [Orbpos()];
        }
        return out;
    }
}
