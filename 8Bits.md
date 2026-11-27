### Red neuronal y entrenamiento en Julia — Arquitectura de 8 bits (FP8 E4M3)

Este documento muestra la implementación, entrenamiento con pesos maestros y evaluación estricta en aritmética de punto flotante de **8 bits (FP8 E4M3)** ($1$ bit de signo, $4$ bits de exponente y $3$ bits fraccionarios; mantisa $n = 4$ bits y redondeo unitario $\epsilon = 2^{-4}$) para un modelo de difusión 1D basado en `WaveNetMini` con `Flux.jl`.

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
println("Arquitectura: 8 bits (FP8 E4M3: n=4 bits, eps=2^-4) | Dispositivo: ", CUDA.functional() ? "CUDA (GPU)" : "CPU")
```

### 1. Operador FP8 E4M3, datos y esquema de ruido

#### Operador matemático de punto flotante de 8 bits

Implementamos el redondeo al número de máquina más cercano en formato **FP8 E4M3** (exponente $m \in [-6, 7]$, *underflow* por debajo de $2^{-6} = 0.015625$ y *overflow* acotado en $240.0$) junto con la función auxiliar para cuantizar todos los pesos y sesgos del modelo.

```julia
# Redondeo al más cercano en FP8 E4M3: 1 signo, 4 exp (m en [-6, 7]), 3 bits fraccionarios
function fl_8bits(x::Float32)
    x == 0f0 && return 0f0
    s = ifelse(x < 0f0, -1f0, 1f0)
    ax = abs(x)
    ax < 0.015625f0 && return 0f0     # Underflow: menor que 2^-6
    ax >= 240f0 && return s * 240f0   # Overflow: máximo representable = 1.875 * 2^7
    m_f = clamp(floor(log2(ax)), -6f0, 7f0)
    escala = exp2(m_f)
    q = ax / escala                   # Mantisa normalizada en [1, 2)
    q_8 = round(q * 8f0) * 0.125f0    # Redondeo a 3 bits fraccionarios (paso 2^-3 = 0.125)
    return s * q_8 * escala
end
fl_8bits(x::Real) = fl_8bits(Float32(x))

# Proyecta todos los pesos y sesgos del modelo a la grilla de 8 bits (compatible con CPU y GPU)
function cuantizar_modelo_8bits(modelo)
    return Flux.fmap(x -> x isa AbstractArray ? fl_8bits.(x) : x, modelo)
end
```

#### Datos sintéticos y calendario de ruido

Definimos la señal sinusoidal pura de $440\text{ Hz}$ y los calendarios de varianza ($\beta$, $\alpha$ y $\bar{\alpha}$): una versión maestra en `Float32` para estabilizar el entrenamiento y una versión cuantizada en FP8 E4M3 para la evaluación y la difusión inversa.

```julia
const FS_8 = 16000
const F0_8 = 440f0
const LARGO_8 = 2048

function lote_pitidos_maestro8(B, largo=LARGO_8)
    n = Float32.(0:largo-1)
    fase = 2f0 * π * rand(Float32, 1, 1, B)
    x = sin.(2f0 * π * (F0_8 / FS_8) .* reshape(n, :, 1, 1) .+ fase)
    return x |> device
end

function lote_pitidos_8(B, largo=LARGO_8)
    n = Float32.(0:largo-1)
    fase = 2f0 * π * rand(Float32, 1, 1, B)
    x = sin.(2f0 * π * (F0_8 / FS_8) .* reshape(n, :, 1, 1) .+ fase)
    return fl_8bits.(x) |> device
end

const T_pasos_8 = 200
# Parámetros maestros para entrenamiento estable
const beta_m8 = collect(range(1f-4, 5f-2, length=T_pasos_8))
const alfa_m8 = 1f0 .- beta_m8
const abar_m8 = cumprod(alfa_m8, dims=1)

# Parámetros estrictamente cuantizados a 8 bits (FP8 E4M3) para inferencia y difusión
const beta_8 = fl_8bits.(beta_m8)
const alfa_8 = fl_8bits.(1f0 .- beta_8)
const abar_8 = fl_8bits.(abar_m8)
@printf("abar_T (8 bits) = %.4f (underflow < 2^-6) | pasos donde alfa_8 == 1.0: %d/%d\n",
        abar_8[end], count(==(1f0), alfa_8), T_pasos_8)
```

### 2. Arquitectura de la red (`WaveNetMini8`)

Construimos el *embedding* sinusoidal temporal, los bloques residuales con convoluciones dilatadas y activación *gated*, y la red principal con soporte para el parámetro `modo_8bits`, que cuantiza las activaciones intermedias y salidas durante la inferencia en 8 bits.

```julia
function emb_tiempo_8(t_cpu, dim=64; modo_8bits=false)
    mitad = dim ÷ 2
    frec = exp.(-log(10000f0) .* Float32.(0:mitad-1) ./ (mitad - 1))
    arg = frec * Float32.(t_cpu)'
    emb = vcat(sin.(arg), cos.(arg))
    return (modo_8bits ? fl_8bits.(emb) : emb) |> device
end

struct Bloque8
    lin_t
    conv
    proy
end
Flux.@layer Bloque8

function Bloque8(C::Int, dil::Int, dim_t::Int)
    lin_t = Dense(dim_t => C)
    conv = Conv((3,), C => 2C, pad=dil, dilation=dil)
    proy = Conv((1,), C => C)
    return Bloque8(lin_t, conv, proy)
end

function (m::Bloque8)(x, te; modo_8bits=false)
    te_lin = reshape(m.lin_t(te), 1, size(x, 2), size(x, 3))
    h = m.conv(x .+ te_lin)
    a, b = Flux.chunk(h, 2, dims=2)
    h_gated = tanh.(a) .* σ.(b)
    out = (x .+ m.proy(h_gated)) .* Float32(sqrt(0.5))
    return modo_8bits ? fl_8bits.(out) : out
end

struct WaveNetMini8
    dim_t::Int
    entrada
    mlp_t
    bloques
    salida
    campo_receptivo::Int
end
Flux.@layer WaveNetMini8 trainable=(entrada, mlp_t, bloques, salida)

function WaveNetMini8(; C=32, capas=8, dim_t=64)
    entrada = Conv((1,), 1 => C)
    mlp_t = Chain(Dense(dim_t => dim_t), x -> x .* σ.(x))
    bloques = [Bloque8(C, 2^k, dim_t) for k in 0:capas-1]
    salida = Chain(Conv((1,), C => C, x -> x .* σ.(x)), Conv((1,), C => 1))
    campo_receptivo = 1 + 2 * (2^capas - 1)
    return WaveNetMini8(dim_t, entrada, mlp_t, bloques, salida, campo_receptivo)
end

function (m::WaveNetMini8)(x, t_cpu; modo_8bits=false)
    te = m.mlp_t(emb_tiempo_8(t_cpu, m.dim_t; modo_8bits=modo_8bits))
    h = m.entrada(x)
    if modo_8bits
        h = fl_8bits.(h)
    end
    for bloque in m.bloques
        h = bloque(h, te; modo_8bits=modo_8bits)
    end
    out = m.salida(h)
    return modo_8bits ? fl_8bits.(out) : out
end
```

### 3. Entrenamiento y cuantización a 8 bits

Entrenamos los pesos maestros en `Float32` usando recorte de gradientes (`ClipNorm`), optimizador `Adam` y decaimiento coseno manual. Al finalizar el entrenamiento, proyectamos todos los pesos de la red estrictamente al formato **FP8 E4M3**.

```julia
function entrenar_8(; capas=8, C=32, pasos=8000, B=32, lr_inicial=5f-4)
    modelo = WaveNetMini8(C=C, capas=capas) |> device
    reglas_opt = OptimiserChain(ClipNorm(1.0), Adam(lr_inicial))
    opt_state = Flux.setup(reglas_opt, modelo)

    hist = Float32[]
    println("Entrenando pesos maestros y cuantizando a 8 bits (FP8 E4M3)...")

    for paso in 1:pasos
        x0 = lote_pitidos_maestro8(B)
        t_cpu = rand(1:T_pasos_8, B)
        eps = randn(Float32, size(x0)...) |> device

        a = reshape(abar_m8[t_cpu], 1, 1, B) |> device
        xt = sqrt.(a) .* x0 .+ sqrt.(1f0 .- a) .* eps

        loss, grads = Flux.withgradient(modelo) do m
            pred = m(xt, t_cpu; modo_8bits=false)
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

    # Conversión estricta de todos los pesos de la red a FP8 E4M3
    modelo_8 = cuantizar_modelo_8bits(modelo)
    return modelo_8, hist
end

modelo_8, hist_8 = entrenar_8(capas=8)
```

### 4. Evaluación de la pérdida por paso temporal $t$

Evaluamos el error cuadrático medio (MSE) de la red operando íntegramente en 8 bits (pesos, señales y activaciones en FP8 E4M3) frente a la línea base trivial.

```julia
function perdida_por_t_8(modelo; ts=(5, 25, 50, 100, 150, 200), B=64)
    modelo_eval = Flux.testmode!(modelo)
    println("\nEvaluación 8 bits (pesos, activaciones y señales en FP8 E4M3):\n  t | pérdida de la red | predicción trivial")
    for tv in ts
        x0 = lote_pitidos_8(B)
        t_cpu = fill(tv, B)
        eps = fl_8bits.(randn(Float32, size(x0)...)) |> device

        a = abar_8[tv]
        xt = fl_8bits.(sqrt(a) .* x0 .+ sqrt(1f0 - a) .* eps)

        pred = modelo_eval(xt, t_cpu; modo_8bits=true)
        mse = Flux.mse(pred, eps)
        triv = 0.5f0 * abar_m8[tv] / (1f0 - abar_m8[tv])
        @printf("%3d | %17.4f | %.4f\n", tv, mse, triv)
    end
end

perdida_por_t_8(modelo_8)
```

### 5. Generación inversa y análisis espectral (Zoom + FFT)

Ejecutamos los $200$ pasos de difusión inversa en aritmética de 8 bits —protegiendo los pasos donde $\bar{\alpha}_t$ se redondea a $1.0$ para evitar divisiones $0/0$— y graficamos las primeras $200$ muestras en el dominio del tiempo junto con el espectro completo mediante la Transformada Rápida de Fourier (FFT).

```julia
function generar_muestras_8(modelo; B=4, largo=LARGO_8)
    modelo_eval = Flux.testmode!(modelo)
    x = fl_8bits.(randn(Float32, largo, 1, B)) |> device

    for t_val in T_pasos_8:-1:1
        t_cpu = fill(t_val, B)
        pred_eps = modelo_eval(x, t_cpu; modo_8bits=true)

        a_t = alfa_8[t_val]
        abar_t = abar_8[t_val]

        if t_val > 1 && abar_t < 1f0
            z = fl_8bits.(randn(Float32, size(x)...)) |> device
            sigma = fl_8bits(sqrt(max(0f0, (1f0 - abar_8[t_val-1]) / (1f0 - abar_t) * (1f0 - a_t))))
        else
            z = zeros(Float32, size(x)...) |> device
            sigma = 0f0
        end

        # Evita 0/0 en los pasos donde FP8 redondea abar_8 a 1.0
        coef = abar_t < 1f0 ? fl_8bits((1f0 - a_t) / sqrt(1f0 - abar_t)) : 0f0
        inv_sqrt_a = fl_8bits(1f0 / sqrt(a_t))
        x = fl_8bits.((x .- coef .* pred_eps) .* inv_sqrt_a .+ sigma .* z)
    end
    return x |> cpu
end

function evaluar_con_fft_8(muestras_generadas; zoom_muestras=200)
    B = size(muestras_generadas, 3)
    graficas = []

    for i in 1:B
        senal = muestras_generadas[:, 1, i]

        # Zoom en el eje X idéntico al de 16 bits para comparar las ondas de cerca
        p_tiempo = plot(senal,
                        xlims=(1, zoom_muestras),
                        lw=1.5,
                        title="Muestra $(i-1) (Primeras$zoom_muestras muestras - 8 bits)",
                        xlabel="Muestra", ylabel="Amplitud",
                        titlefontsize=9, legend=false)

        # FFT sobre la señal completa de 2048 muestras
        espectro = abs.(fft(senal))
        frecuencias = fftfreq(LARGO_8, FS_8)

        mitad = 1:(LARGO_8 ÷ 2)
        frec_pos = frecuencias[mitad]
        espectro_pos = espectro[mitad]

        frec_dominante = frec_pos[argmax(espectro_pos)]
        potencia_total = sum(espectro_pos)
        banda = (frec_pos .>= 410) .& (frec_pos .<= 470)
        porcentaje = potencia_total > 0 ? (sum(espectro_pos[banda]) / potencia_total) * 100 : 0.0

        @printf("8 bits - muestra %d: frec. dom. %6.1f Hz | %5.1f%% en 440±30 Hz | std %.4f\n",
                i-1, frec_dominante, porcentaje, std(senal))

        p_fft = plot(frec_pos, espectro_pos,
                     xlims=(0, 1000),
                     lw=1.5,
                     title="FFT (8 bits) - Dom: $(round(frec_dominante, digits=1)) Hz",
                     xlabel="Frecuencia (Hz)",
                     titlefontsize=9, legend=false)

        push!(graficas, p_tiempo, p_fft)
    end

    p = plot(graficas..., layout=(B, 2), size=(1100, 220*B), dpi=300,
             plot_title="WaveNet - Punto Flotante de 8 bits (FP8 E4M3)")
    savefig(p, "wavenet_8bits_zoom.png")
    display(p)
end

muestras_8 = generar_muestras_8(modelo_8, B=4)
evaluar_con_fft_8(muestras_8, zoom_muestras=200)
```
