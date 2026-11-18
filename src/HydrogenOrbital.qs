// Proyecto - Simulacion del orbital 2s del atomo de Hidrogeno
// Fase Cuantica: Radius (r = 0..15 con prob del grafico 2s) y Orbpos (theta = 0..359 uniforme)
// GabrielVizcarrondo

namespace HydrogenOrbital {

    import Std.Intrinsic.*;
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

    // Devuelve el radio r en {0,...,15} con la distribucion de la tabla 2s.
    // Usa 4 qubits (2^4 = 16 estados) y PreparePureStateD con amplitudes sqrt(p_i).
    // Las amplitudes se reordenan por bit-reverse porque PreparePureStateD usa
    // big-endian y ResultArrayAsInt usa little-endian.
    operation Radius() : Int {
        use qubits = Qubit[4];
        let probs = RadiusProbabilities();
        mutable reordered = [0.0, size = 16];
        for i in 0..15 {
            set reordered w/= BitReverse(i, 4) <- probs[i];
        }
        let amplitudes = Mapped(Sqrt, reordered);
        PreparePureStateD(amplitudes, qubits);
        let results = MResetEachZ(qubits);
        return ResultArrayAsInt(results);
    }

    // Devuelve un angulo theta en {0,...,359} uniformemente aleatorio.
    // Usa 9 qubits (2^9 = 512 estados): 360 valores con amplitud 1/sqrt(360)
    // y los demas con amplitud 0. Las amplitudes se reordenan por bit-reverse.
    operation Orbpos() : Int {
        use qubits = Qubit[9];
        mutable probs = [0.0, size = 512];
        let p = 1.0 / 360.0;
        for i in 0..359 {
            set probs w/= BitReverse(i, 9) <- p;
        }
        let amplitudes = Mapped(Sqrt, probs);
        PreparePureStateD(amplitudes, qubits);
        let results = MResetEachZ(qubits);
        return ResultArrayAsInt(results);
    }
}
