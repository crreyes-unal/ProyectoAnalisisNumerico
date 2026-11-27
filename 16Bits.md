### Red neuronal y entrenamiento en Julia — Arquitectura de 16 bits (`Float16`)

Este documento muestra la implementación, entrenamiento con pesos maestros en `Float32` y conversión estricta a media precisión de **16 bits (`Float16`)** para la evaluación y difusión inversa de un modelo de difusión 1D basado en `WaveNetMini16` con `Flux.jl`.

### 0. Dependencias y configuración inicial

Importamos las librerías necesarias para la red neuronal, optimización, cálculo espectral y visualización, y detectamos si hay soporte para GPU mediante CUDA.

```julia
using Flux
using CUDA
using Statistics
using Printf
using Optimisers
using Plots
using FFTW

device = CUDA.functional() ? gpu : cpu
println("Arquitectura: 16 bits (Float16) | Dispositivo: ", CUDA.functional() ? "CUDA (GPU)" : "CPU")
```

### 1. Datos y esquema de ruido

Definimos la señal sinusoidal pura de $440\text{ Hz}$ y los calendarios de varianza ($\beta$, $\alpha$ y $\bar{\alpha}$): una versión maestra en `Float32` para acumular gradientes sin *overflow* durante el entrenamiento y una versión en `Float16` para la inferencia y la difusión inversa.

```julia
const FS_16 = 16000
const F0_16 = 440f0
const LARGO_16 = 2048

function lote_pitidos_maestro(B, largo=LARGO_16)
    n = Float32.(0:largo-1)
    fase = 2f0 * π * rand(Float32, 1, 1, B)
    x = sin.(2f0 * π * (F0_16 / FS_16) .* reshape(n, :, 1, 1) .+ fase)
    return x |> device
end

function lote_pitidos_16(B, largo=LARGO_16)
    n = Float32.(0:largo-1)
    fase = 2f0 * π * rand(Float32, 1, 1, B)
    x = Float16.(sin.(2f0 * π * (F0_16 / FS_16) .* reshape(n, :, 1, 1) .+ fase))
    return x |> device
end

const T_pasos_16 = 200
# Parámetros maestros para acumular gradientes sin overflow
const beta_m = collect(range(1f-4, 5f-2, length=T_pasos_16))
const alfa_m = 1f0 .- beta_m
const abar_m = cumprod(alfa_m, dims=1)

# Parámetros estrictamente en 16 bits (Float16) para inferencia y difusión
const beta_16 = Float16.(beta_m)
const alfa_16 = Float16(1.0) .- beta_16
const abar_16 = Float16.(abar_m)
@printf("abar_T (16 bits) = %.4f | alfa_16[1] = %.4f (1e-4 absorbido en Float16)\n",
        Float32(abar_16[end]), Float32(alfa_16[1]))
```

### 2. Arquitectura de la red (`WaveNetMini16`)

Construimos el *embedding* sinusoidal temporal, los bloques residuales con convoluciones dilatadas y activación *gated*, y la red principal adaptable automáticamente al tipo de dato de entrada (`Float32` durante el entrenamiento y `Float16` durante la inferencia).

```julia
function emb_tiempo_16(t_cpu, ::Type{T}, dim=64) where {T<:AbstractFloat}
    mitad = dim ÷ 2
    frec = T.(exp.(-log(10000.0) .* (0:mitad-1) ./ (mitad - 1)))
    arg = frec * T.(t_cpu)'
    return vcat(sin.(arg), cos.(arg)) |> device
end

struct Bloque16
    lin_t
    conv
    proy
end
Flux.@layer Bloque16

function Bloque16(C::Int, dil::Int, dim_t::Int)
    lin_t = Dense(dim_t => C)
    conv = Conv((3,), C => 2C, pad=dil, dilation=dil)
    proy = Conv((1,), C => C)
    return Bloque16(lin_t, conv, proy)
end

function (m::Bloque16)(x, te)
    T = eltype(x)
    te_lin = reshape(m.lin_t(te), 1, size(x, 2), size(x, 3))
    h = m.conv(x .+ te_lin)
    a, b = Flux.chunk(h, 2, dims=2)
    h_gated = tanh.(a) .* σ.(b)
    return (x .+ m.proy(h_gated)) .* T(sqrt(0.5))
end

struct WaveNetMini16
    dim_t::Int
    entrada
    mlp_t
    bloques
    salida
    campo_receptivo::Int
end
Flux.@layer WaveNetMini16 trainable=(entrada, mlp_t, bloques, salida)

function WaveNetMini16(; C=32, capas=8, dim_t=64)
    entrada = Conv((1,), 1 => C)
    mlp_t = Chain(Dense(dim_t => dim_t), x -> x .* σ.(x))
    bloques = [Bloque16(C, 2^k, dim_t) for k in 0:capas-1]
    salida = Chain(Conv((1,), C => C, x -> x .* σ.(x)), Conv((1,), C => 1))
    campo_receptivo = 1 + 2 * (2^capas - 1)
    return WaveNetMini16(dim_t, entrada, mlp_t, bloques, salida, campo_receptivo)
end

function (m::WaveNetMini16)(x, t_cpu)
    te = m.mlp_t(emb_tiempo_16(t_cpu, eltype(x), m.dim_t))
    h = m.entrada(x)
    for bloque in m.bloques
        h = bloque(h, te)
    end
    return m.salida(h)
end
```

### 3. Entrenamiento estable y conversión a 16 bits

Entrenamos los pesos maestros en `Float32` usando recorte de gradientes (`ClipNorm`), optimizador `Adam` y decaimiento coseno manual. Al finalizar el entrenamiento, convertimos todos los pesos de la red estrictamente a `Float16` mediante `Flux.f16`.

```julia
function entrenar_16(; capas=8, C=32, pasos=8000, B=32, lr_inicial=5f-4)
    modelo = WaveNetMini16(C=C, capas=capas) |> device
    reglas_opt = OptimiserChain(ClipNorm(1.0), Adam(lr_inicial))
    opt_state = Flux.setup(reglas_opt, modelo)

    hist = Float32[]
    println("Entrenando pesos maestros y convirtiendo a 16 bits (Float16)...")

    for paso in 1:pasos
        x0 = lote_pitidos_maestro(B)
        t_cpu = rand(1:T_pasos_16, B)
        eps = randn(Float32, size(x0)...) |> device

        a = reshape(abar_m[t_cpu], 1, 1, B) |> device
        xt = sqrt.(a) .* x0 .+ sqrt.(1f0 .- a) .* eps

        loss, grads = Flux.withgradient(modelo) do m
            pred = m(xt, t_cpu)
            Flux.mse(pred, eps)
        end

        Flux.update!(opt_state, modelo, grads[1])

        lr_actual = 1f-5 + 0.5f0 * (lr_inicial - 1f-5) * (1f0 + cos(Float32(π) * paso / pasos))
        Optimisers.adjust!(opt_state, lr_actual)

        push!(hist, Float32(loss))
        if paso % 500 == 0
            @printf("paso %d/%d | pérdida media: %.4f\n", paso, pasos, mean(hist[end-499:end]))
        end
    end

    # Conversión estricta de todos los pesos de la red a 16 bits (Float16)
    modelo_16 = modelo |> Flux.f16
    return modelo_16, hist
end

modelo_16, hist_16 = entrenar_16(capas=8)
```

### 4. Evaluación de la pérdida por paso temporal $t$

Evaluamos el error cuadrático medio (MSE) con la red y las señales operando en `Float16` frente a la línea base trivial, promoviendo únicamente la suma final del MSE a `Float32` para evitar *overflow* sobre las $131{,}072$ muestras del lote.

```julia
function perdida_por_t_16(modelo; ts=(5, 25, 50, 100, 150, 200), B=64)
    modelo_eval = Flux.testmode!(modelo)
    println("\nEvaluación 16 bits (red y señales en Float16):\n  t | pérdida de la red | predicción trivial")
    for tv in ts
        x0 = lote_pitidos_16(B)
        t_cpu = fill(tv, B)
        eps = randn(Float16, size(x0)...) |> device

        a = abar_16[tv]
        xt = sqrt(a) .* x0 .+ sqrt(Float16(1.0) - a) .* eps

        pred = modelo_eval(xt, t_cpu)
        # Se promueve únicamente al calcular la suma del MSE para evitar overflow sobre 131,072 muestras
        mse = Flux.mse(Float32.(pred), Float32.(eps))
        triv = Float32(Float16(0.5) * a / (Float16(1.0) - a))
        @printf("%3d | %17.4f | %.4f\n", tv, mse, triv)
    end
end

perdida_por_t_16(modelo_16)
```

### 5. Generación inversa y análisis espectral (FFT)

Ejecutamos los $200$ pasos de difusión inversa estrictamente en `Float16` —protegiendo el paso donde `Float16` absorbe $\beta_1 = 10^{-4}$ y redondea $\bar{\alpha}_1$ a $1.0$ para evitar divisiones $0/0$— y graficamos las muestras en el dominio del tiempo junto con su espectro mediante la Transformada Rápida de Fourier (FFT).

```julia
function generar_muestras_16(modelo; B=4, largo=LARGO_16)
    modelo_eval = Flux.testmode!(modelo)
    x = randn(Float16, largo, 1, B) |> device

    for t_val in T_pasos_16:-1:1
        t_cpu = fill(t_val, B)
        pred_eps = modelo_eval(x, t_cpu)

        a_t = alfa_16[t_val]
        abar_t = abar_16[t_val]

        if t_val > 1 && abar_t < Float16(1.0)
            z = randn(Float16, size(x)...) |> device
            sigma = sqrt((Float16(1.0) - abar_16[t_val-1]) / (Float16(1.0) - abar_t) * (Float16(1.0) - a_t))
        else
            z = zeros(Float16, size(x)...) |> device
            sigma = Float16(0.0)
        end

        # Evita 0/0 cuando Float16 absorbe beta_1 = 1e-4 redondeando abar_16[1] a 1.0
        coef = abar_t < Float16(1.0) ? (Float16(1.0) - a_t) / sqrt(Float16(1.0) - abar_t) : Float16(0.0)
        x = (x .- coef .* pred_eps) ./ sqrt(a_t) .+ sigma .* z
    end
    return x |> cpu
end

function evaluar_con_fft_16(muestras_generadas)
    B = size(muestras_generadas, 3)
    p = plot(layout=(B, 2), size=(900, 150*B), legend=false,
             plot_title="WaveNet - Media Precisión (16 bits / Float16)")

    for i in 1:B
        senal_16 = muestras_generadas[:, 1, i]
        senal = Float32.(senal_16) # Conversión únicamente para FFTW

        plot!(p[i, 1], senal, title="Muestra $(i-1) (Tiempo - 16 bits)", ylabel="Amplitud", titlefontsize=9)

        espectro = abs.(fft(senal))
        frecuencias = fftfreq(LARGO_16, FS_16)

        mitad = 1:(LARGO_16 ÷ 2)
        frec_pos = frecuencias[mitad]
        espectro_pos = espectro[mitad]

        frec_dominante = frec_pos[argmax(espectro_pos)]
        potencia_total = sum(espectro_pos)
        banda = (frec_pos .>= 410) .& (frec_pos .<= 470)
        porcentaje = (sum(espectro_pos[banda]) / potencia_total) * 100

        @printf("16 bits - muestra %d: frec. dom. %6.1f Hz | %5.1f%% en 440±30 Hz | std %.4f\n",
                i-1, frec_dominante, porcentaje, std(senal))

        plot!(p[i, 2], frec_pos, espectro_pos, xlims=(0, 1000),
              title="FFT (16 bits) - Dom: $(round(frec_dominante, digits=1)) Hz", titlefontsize=9)
    end
    savefig(p, "wavenet_16bits.png")
    display(p)
end

muestras_16 = generar_muestras_16(modelo_16, B=4)
evaluar_con_fft_16(muestras_16)
```
