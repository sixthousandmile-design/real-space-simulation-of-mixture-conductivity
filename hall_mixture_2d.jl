using LinearAlgebra
using SparseArrays
using Random
using Statistics
using Printf

const HAVE_PLOTS = try
    @eval using Plots
    true
catch err
    @warn "Plots.jl is not available, so figure generation is skipped." exception=err
    false
end

Base.@kwdef struct HallBarParams
    Nx::Int = 700
    Ny::Int = 600
    dx::Float64 = 1.0
    dy::Float64 = 1.0

    # Random mixture settings.
    p_A::Float64 = 0.5
    corr_len_cells::Float64 = 4.0
    seed::Int = 12345

    # Local resistivity tensors:
    # rho = [rho_xx  rho_xy; -rho_xy  rho_xx]
    rho_xx_A::Float64 = 10.0
    rho_xy_A::Float64 = 1.0
    rho_xx_B::Float64 = 1.0
    rho_xy_B::Float64 = 1.0

    # Exactly rho_xx=0 makes the continuum PDE non-elliptic.  This floor is
    # only used when abs(rho_xx) is smaller than the floor.
    rho_xx_floor::Float64 = 1e-6

    current::Float64 = 1.0
    probe_x1_frac::Float64 = 0.35
    probe_x2_frac::Float64 = 0.65
    hall_x_frac::Float64 = 0.50
    probe_width_cells::Int = 7

    make_figures::Bool = true
    outdir::String = "hall_mixture_output"
end

Base.@kwdef struct SweepParams
    p_values::Vector{Float64} = collect(range(0.0, 1.0, length=10))
    n_realizations::Int = 3
    seed_stride::Int = 1000
    use_threads::Bool = true
end

cell_id(i, j, Nx) = i + (j - 1) * Nx

function checked_params(p::HallBarParams)
    0.0 <= p.p_A <= 1.0 || error("p_A must be between 0 and 1.")
    p.Nx >= 3 || error("Nx must be at least 3.")
    p.Ny >= 3 || error("Ny must be at least 3.")
    p.dx > 0 || error("dx must be positive.")
    p.dy > 0 || error("dy must be positive.")
    p.current != 0 || error("current must be nonzero.")
    p.rho_xx_floor > 0 || error("rho_xx_floor must be positive.")
    0.0 < p.probe_x1_frac < p.probe_x2_frac < 1.0 ||
        error("Require 0 < probe_x1_frac < probe_x2_frac < 1.")
    0.0 < p.hall_x_frac < 1.0 || error("hall_x_frac must be between 0 and 1.")
    p.probe_width_cells >= 1 || error("probe_width_cells must be positive.")
    return p
end

function checked_sweep_params(s::SweepParams)
    !isempty(s.p_values) || error("p_values cannot be empty.")
    all((0.0 .<= s.p_values) .& (s.p_values .<= 1.0)) ||
        error("All p_values must be between 0 and 1.")
    s.n_realizations >= 1 || error("n_realizations must be at least 1.")
    s.seed_stride >= s.n_realizations ||
        error("seed_stride should be at least n_realizations to avoid repeated seeds.")
    return s
end

function replace_params(p::HallBarParams; kwargs...)
    vals = Dict{Symbol,Any}()
    for name in fieldnames(HallBarParams)
        vals[name] = getfield(p, name)
    end
    for (name, value) in kwargs
        name in fieldnames(HallBarParams) || error("Unknown HallBarParams field: $name")
        vals[name] = value
    end
    return HallBarParams(; vals...)
end

function gaussian_kernel1d(sigma_cells::Float64)
    if sigma_cells <= 0
        return [1.0]
    end
    radius = max(1, ceil(Int, 3 * sigma_cells))
    xs = collect(-radius:radius)
    k = exp.(-0.5 .* (xs ./ sigma_cells).^2)
    return k ./ sum(k)
end

function smooth_periodic_axis(A::AbstractMatrix{<:Real}, k::Vector{Float64}, axis::Int)
    Nx, Ny = size(A)
    radius = div(length(k) - 1, 2)
    B = zeros(Float64, Nx, Ny)

    if axis == 1
        for j in 1:Ny, i in 1:Nx
            s = 0.0
            for m in -radius:radius
                s += k[m + radius + 1] * A[mod1(i + m, Nx), j]
            end
            B[i, j] = s
        end
    elseif axis == 2
        for j in 1:Ny, i in 1:Nx
            s = 0.0
            for m in -radius:radius
                s += k[m + radius + 1] * A[i, mod1(j + m, Ny)]
            end
            B[i, j] = s
        end
    else
        error("axis must be 1 or 2.")
    end
    return B
end

function correlated_phase_map(p::HallBarParams)
    rng = MersenneTwister(p.seed)
    raw = randn(rng, p.Nx, p.Ny)
    k = gaussian_kernel1d(p.corr_len_cells)
    field = smooth_periodic_axis(smooth_periodic_axis(raw, k, 1), k, 2)

    n_total = p.Nx * p.Ny
    n_A = round(Int, p.p_A * n_total)
    phase_A = falses(p.Nx, p.Ny)
    if n_A > 0
        order = sortperm(vec(field), rev=true)
        vec(phase_A)[order[1:n_A]] .= true
    end
    return phase_A, field
end

function regularized_rxx(rxx::Float64, floor::Float64)
    if abs(rxx) >= floor
        return rxx
    end
    return rxx < 0 ? -floor : floor
end

function resistivity_to_conductivity(rho_xx::Float64, rho_xy::Float64, floor::Float64)
    rxx = regularized_rxx(rho_xx, floor)
    denom = rxx^2 + rho_xy^2
    sxx = rxx / denom
    sh = rho_xy / denom
    return sxx, sh, rxx
end

function material_from_phase(phase_A::BitMatrix, p::HallBarParams)
    Nx, Ny = size(phase_A)
    rho_xx = zeros(Float64, Nx, Ny)
    rho_xy = zeros(Float64, Nx, Ny)
    sxx = zeros(Float64, Nx, Ny)
    sh = zeros(Float64, Nx, Ny)

    sxx_A, sh_A, rxx_A_used =
        resistivity_to_conductivity(p.rho_xx_A, p.rho_xy_A, p.rho_xx_floor)
    sxx_B, sh_B, rxx_B_used =
        resistivity_to_conductivity(p.rho_xx_B, p.rho_xy_B, p.rho_xx_floor)

    for j in 1:Ny, i in 1:Nx
        if phase_A[i, j]
            rho_xx[i, j] = rxx_A_used
            rho_xy[i, j] = p.rho_xy_A
            sxx[i, j] = sxx_A
            sh[i, j] = sh_A
        else
            rho_xx[i, j] = rxx_B_used
            rho_xy[i, j] = p.rho_xy_B
            sxx[i, j] = sxx_B
            sh[i, j] = sh_B
        end
    end

    return rho_xx, rho_xy, sxx, sh
end

harmonic_mean(a, b) = (a + b) == 0 ? 0.0 : 2 * a * b / (a + b)

function add_entry!(rows, cols, vals, row, col, val)
    if val != 0.0
        push!(rows, row)
        push!(cols, col)
        push!(vals, val)
    end
    return nothing
end

function add_vy_at_vertical_face!(rows, cols, vals, row, il, ir, j, coeff, Nx, Ny, dy)
    if Ny == 1 || coeff == 0.0
        return nothing
    end

    if j == 1
        c = coeff / (2 * dy)
        add_entry!(rows, cols, vals, row, cell_id(il, j + 1, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j + 1, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(il, j, Nx),     -c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j, Nx),     -c)
    elseif j == Ny
        c = coeff / (2 * dy)
        add_entry!(rows, cols, vals, row, cell_id(il, j, Nx),      c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j, Nx),      c)
        add_entry!(rows, cols, vals, row, cell_id(il, j - 1, Nx), -c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j - 1, Nx), -c)
    else
        c = coeff / (4 * dy)
        add_entry!(rows, cols, vals, row, cell_id(il, j + 1, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j + 1, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(il, j - 1, Nx), -c)
        add_entry!(rows, cols, vals, row, cell_id(ir, j - 1, Nx), -c)
    end
    return nothing
end

function add_vx_at_horizontal_face!(rows, cols, vals, row, i, jb, jt, coeff, Nx, Ny, dx)
    if Nx == 1 || coeff == 0.0
        return nothing
    end

    if i == 1
        c = coeff / (2 * dx)
        add_entry!(rows, cols, vals, row, cell_id(i + 1, jb, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(i + 1, jt, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(i, jb, Nx),     -c)
        add_entry!(rows, cols, vals, row, cell_id(i, jt, Nx),     -c)
    elseif i == Nx
        c = coeff / (2 * dx)
        add_entry!(rows, cols, vals, row, cell_id(i, jb, Nx),      c)
        add_entry!(rows, cols, vals, row, cell_id(i, jt, Nx),      c)
        add_entry!(rows, cols, vals, row, cell_id(i - 1, jb, Nx), -c)
        add_entry!(rows, cols, vals, row, cell_id(i - 1, jt, Nx), -c)
    else
        c = coeff / (4 * dx)
        add_entry!(rows, cols, vals, row, cell_id(i + 1, jb, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(i + 1, jt, Nx),  c)
        add_entry!(rows, cols, vals, row, cell_id(i - 1, jb, Nx), -c)
        add_entry!(rows, cols, vals, row, cell_id(i - 1, jt, Nx), -c)
    end
    return nothing
end

function assemble_system(sxx::Matrix{Float64}, sh::Matrix{Float64}, p::HallBarParams)
    Nx, Ny = size(sxx)
    n = Nx * Ny
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    sizehint!(rows, 12n)
    sizehint!(cols, 12n)
    sizehint!(vals, 12n)
    b = zeros(Float64, n)

    qx = p.current / (Ny * p.dy)

    for j in 1:Ny, i in 1:Nx
        row = cell_id(i, j, Nx)

        if i < Nx
            sf = harmonic_mean(sxx[i, j], sxx[i + 1, j])
            hf = 0.5 * (sh[i, j] + sh[i + 1, j])
            c = p.dy * sf / p.dx
            add_entry!(rows, cols, vals, row, row, c)
            add_entry!(rows, cols, vals, row, cell_id(i + 1, j, Nx), -c)
            add_vy_at_vertical_face!(rows, cols, vals, row, i, i + 1, j,
                                     p.dy * hf, Nx, Ny, p.dy)
        else
            b[row] -= qx * p.dy
        end

        if i > 1
            sf = harmonic_mean(sxx[i - 1, j], sxx[i, j])
            hf = 0.5 * (sh[i - 1, j] + sh[i, j])
            c = p.dy * sf / p.dx
            add_entry!(rows, cols, vals, row, row, c)
            add_entry!(rows, cols, vals, row, cell_id(i - 1, j, Nx), -c)
            add_vy_at_vertical_face!(rows, cols, vals, row, i - 1, i, j,
                                     -p.dy * hf, Nx, Ny, p.dy)
        else
            b[row] -= -qx * p.dy
        end

        if j < Ny
            sf = harmonic_mean(sxx[i, j], sxx[i, j + 1])
            hf = 0.5 * (sh[i, j] + sh[i, j + 1])
            c = p.dx * sf / p.dy
            add_entry!(rows, cols, vals, row, row, c)
            add_entry!(rows, cols, vals, row, cell_id(i, j + 1, Nx), -c)
            add_vx_at_horizontal_face!(rows, cols, vals, row, i, j, j + 1,
                                       -p.dx * hf, Nx, Ny, p.dx)
        end

        if j > 1
            sf = harmonic_mean(sxx[i, j - 1], sxx[i, j])
            hf = 0.5 * (sh[i, j - 1] + sh[i, j])
            c = p.dx * sf / p.dy
            add_entry!(rows, cols, vals, row, row, c)
            add_entry!(rows, cols, vals, row, cell_id(i, j - 1, Nx), -c)
            add_vx_at_horizontal_face!(rows, cols, vals, row, i, j - 1, j,
                                       p.dx * hf, Nx, Ny, p.dx)
        end
    end

    A = sparse(rows, cols, vals, n, n)
    c = sparse(1:n, ones(Int, n), ones(Float64, n), n, 1)
    r = sparse(ones(Int, n), 1:n, ones(Float64, n), 1, n)
    K = [A c; r spzeros(1, 1)]
    rhs = vcat(b, 0.0)
    return K, rhs, A, b
end

function solve_potential(sxx::Matrix{Float64}, sh::Matrix{Float64}, p::HallBarParams)
    K, rhs, A, b = assemble_system(sxx, sh, p)
    sol = K \ rhs
    V = reshape(sol[1:end - 1], p.Nx, p.Ny)
    residual = norm(A * vec(V) - b) / max(norm(b), eps())
    return V, residual
end

function grad_centered(V::Matrix{Float64}, i, j, dx, dy)
    Nx, Ny = size(V)
    if i == 1
        vx = (V[i + 1, j] - V[i, j]) / dx
    elseif i == Nx
        vx = (V[i, j] - V[i - 1, j]) / dx
    else
        vx = (V[i + 1, j] - V[i - 1, j]) / (2 * dx)
    end

    if j == 1
        vy = (V[i, j + 1] - V[i, j]) / dy
    elseif j == Ny
        vy = (V[i, j] - V[i, j - 1]) / dy
    else
        vy = (V[i, j + 1] - V[i, j - 1]) / (2 * dy)
    end

    return vx, vy
end

function cell_currents(V::Matrix{Float64}, sxx::Matrix{Float64}, sh::Matrix{Float64},
                       p::HallBarParams)
    Nx, Ny = size(V)
    Jx = zeros(Float64, Nx, Ny)
    Jy = zeros(Float64, Nx, Ny)
    for j in 1:Ny, i in 1:Nx
        vx, vy = grad_centered(V, i, j, p.dx, p.dy)
        Jx[i, j] = -sxx[i, j] * vx + sh[i, j] * vy
        Jy[i, j] = -sh[i, j] * vx - sxx[i, j] * vy
    end
    return Jx, Jy
end

function averaged_field_response(V::Matrix{Float64}, Jx::Matrix{Float64},
                                 Jy::Matrix{Float64}, p::HallBarParams)
    Nx, Ny = size(V)
    sum_Ex = 0.0
    sum_Ey = 0.0

    for j in 1:Ny, i in 1:Nx
        vx, vy = grad_centered(V, i, j, p.dx, p.dy)
        sum_Ex += -vx
        sum_Ey += -vy
    end

    Ex = sum_Ex / (Nx * Ny)
    Ey = sum_Ey / (Nx * Ny)
    Jx_avg = mean(Jx)
    Jy_avg = mean(Jy)

    E2 = Ex^2 + Ey^2
    J2 = Jx_avg^2 + Jy_avg^2
    E2 > eps() || error("Average electric field is too close to zero.")
    J2 > eps() || error("Average current density is too close to zero.")

    # Tensor conventions:
    # J = [sigma_xx  sigma_xy; -sigma_xy  sigma_xx] E
    # E = [rho_xx    rho_xy;   -rho_xy    rho_xx] J
    sigma_xx = (Jx_avg * Ex + Jy_avg * Ey) / E2
    sigma_xy = (Jx_avg * Ey - Jy_avg * Ex) / E2
    rho_xx = (Ex * Jx_avg + Ey * Jy_avg) / J2
    rho_xy = (Ex * Jy_avg - Ey * Jx_avg) / J2

    return (
        Ex = Ex,
        Ey = Ey,
        Jx = Jx_avg,
        Jy = Jy_avg,
        rho_xx = rho_xx,
        rho_xy = rho_xy,
        sigma_xx = sigma_xx,
        sigma_xy = sigma_xy,
    )
end

function vy_at_vertical_face(V::Matrix{Float64}, il, ir, j, dy)
    Nx, Ny = size(V)
    if j == 1
        return ((V[il, j + 1] + V[ir, j + 1]) - (V[il, j] + V[ir, j])) / (2 * dy)
    elseif j == Ny
        return ((V[il, j] + V[ir, j]) - (V[il, j - 1] + V[ir, j - 1])) / (2 * dy)
    else
        return ((V[il, j + 1] + V[ir, j + 1]) -
                (V[il, j - 1] + V[ir, j - 1])) / (4 * dy)
    end
end

function total_current_through_xface(V::Matrix{Float64}, sxx::Matrix{Float64},
                                     sh::Matrix{Float64}, p::HallBarParams,
                                     iface::Int)
    Nx, Ny = size(V)
    1 <= iface < Nx || error("iface must be between 1 and Nx - 1.")
    total = 0.0
    for j in 1:Ny
        sf = harmonic_mean(sxx[iface, j], sxx[iface + 1, j])
        hf = 0.5 * (sh[iface, j] + sh[iface + 1, j])
        vx = (V[iface + 1, j] - V[iface, j]) / p.dx
        vy = vy_at_vertical_face(V, iface, iface + 1, j, p.dy)
        jx = -sf * vx + hf * vy
        total += jx * p.dy
    end
    return total
end

function interp1_cell_centered(values::AbstractVector{<:Real}, x::Float64, dx::Float64)
    n = length(values)
    u = clamp(x / dx + 0.5, 1.0, Float64(n))
    i0 = floor(Int, u)
    if i0 >= n
        return Float64(values[n])
    end
    if i0 < 1
        return Float64(values[1])
    end
    a = u - i0
    return (1 - a) * values[i0] + a * values[i0 + 1]
end

function edge_values(V::Matrix{Float64}, edge::Symbol)
    Nx, Ny = size(V)
    if edge == :top
        return V[:, Ny] .+ 0.5 .* (V[:, Ny] .- V[:, Ny - 1])
    elseif edge == :bottom
        return V[:, 1] .- 0.5 .* (V[:, 2] .- V[:, 1])
    else
        error("edge must be :top or :bottom.")
    end
end

function edge_probe_voltage(V::Matrix{Float64}, p::HallBarParams, x::Float64, edge::Symbol)
    L = p.Nx * p.dx
    n = max(1, p.probe_width_cells)
    width = (n - 1) * p.dx
    xs = n == 1 ? [x] : collect(range(x - 0.5 * width, x + 0.5 * width, length=n))
    vals = edge_values(V, edge)
    return mean(interp1_cell_centered(vals, clamp(xx, 0.0, L), p.dx) for xx in xs)
end

function effective_resistivities(V::Matrix{Float64}, p::HallBarParams)
    L = p.Nx * p.dx
    W = p.Ny * p.dy
    x1 = p.probe_x1_frac * L
    x2 = p.probe_x2_frac * L
    xh = p.hall_x_frac * L
    Lprobe = x2 - x1

    V1_top = edge_probe_voltage(V, p, x1, :top)
    V2_top = edge_probe_voltage(V, p, x2, :top)
    V1_bot = edge_probe_voltage(V, p, x1, :bottom)
    V2_bot = edge_probe_voltage(V, p, x2, :bottom)
    Vh_top = edge_probe_voltage(V, p, xh, :top)
    Vh_bot = edge_probe_voltage(V, p, xh, :bottom)

    dVxx_top = V1_top - V2_top
    dVxx_bot = V1_bot - V2_bot
    dVxx = 0.5 * (dVxx_top + dVxx_bot)
    dVxy = Vh_top - Vh_bot

    Rxx = dVxx / p.current
    Rxy = dVxy / p.current
    rho_xx_eff = Rxx * W / Lprobe
    rho_xy_eff = Rxy

    return (
        rho_xx = rho_xx_eff,
        rho_xy = rho_xy_eff,
        Rxx = Rxx,
        Rxy = Rxy,
        dVxx_top = dVxx_top,
        dVxx_bottom = dVxx_bot,
        dVxy = dVxy,
        x1 = x1,
        x2 = x2,
        xh = xh,
        Lprobe = Lprobe,
        W = W,
    )
end

function simulate(p::HallBarParams; phase_A=nothing)
    checked_params(p)
    if phase_A === nothing
        phase_A, field = correlated_phase_map(p)
    else
        size(phase_A) == (p.Nx, p.Ny) || error("phase_A has the wrong size.")
        field = zeros(Float64, p.Nx, p.Ny)
    end

    rho_xx, rho_xy, sxx, sh = material_from_phase(phase_A, p)
    V, residual = solve_potential(sxx, sh, p)
    Jx, Jy = cell_currents(V, sxx, sh, p)
    eff = effective_resistivities(V, p)
    avg = averaged_field_response(V, Jx, Jy, p)
    midface = max(1, min(p.Nx - 1, round(Int, p.Nx / 2)))
    Imid = total_current_through_xface(V, sxx, sh, p, midface)

    return (
        params = p,
        phase_A = phase_A,
        random_field = field,
        rho_xx = rho_xx,
        rho_xy = rho_xy,
        sxx = sxx,
        sh = sh,
        V = V,
        Jx = Jx,
        Jy = Jy,
        effective = eff,
        averaged = avg,
        linear_residual = residual,
        current_midface = Imid,
        phase_fraction_A = mean(phase_A),
    )
end

function check_close(name, value, expected; rtol=2e-3, atol=1e-8)
    err = abs(value - expected)
    ok = err <= atol + rtol * max(abs(expected), 1.0)
    ok || error(@sprintf("%s failed: value %.8g, expected %.8g, abs error %.3g",
                         name, value, expected, err))
    return nothing
end

function run_self_checks()
    println("Running self-checks...")

    p1 = HallBarParams(Nx=60, Ny=30, p_A=1.0, corr_len_cells=0.0,
                       rho_xx_A=10.0, rho_xy_A=1.0,
                       rho_xx_B=10.0, rho_xy_B=1.0,
                       rho_xx_floor=1e-12, current=1.0,
                       make_figures=false)
    r1 = simulate(p1; phase_A=trues(p1.Nx, p1.Ny))
    check_close("uniform rho_xx", r1.effective.rho_xx, 10.0)
    check_close("uniform rho_xy", r1.effective.rho_xy, 1.0)
    check_close("uniform averaged rho_xx", r1.averaged.rho_xx, 10.0)
    check_close("uniform averaged rho_xy", r1.averaged.rho_xy, 1.0)
    check_close("uniform averaged sigma_xx", r1.averaged.sigma_xx, 10.0 / 101.0)
    check_close("uniform averaged sigma_xy", r1.averaged.sigma_xy, -1.0 / 101.0)
    check_close("uniform current conservation", r1.current_midface, p1.current;
                rtol=1e-8, atol=1e-8)

    p2 = HallBarParams(Nx=60, Ny=30, p_A=1.0, corr_len_cells=0.0,
                       rho_xx_A=10.0, rho_xy_A=-1.0,
                       rho_xx_B=10.0, rho_xy_B=-1.0,
                       rho_xx_floor=1e-12, current=1.0,
                       make_figures=false)
    r2 = simulate(p2; phase_A=trues(p2.Nx, p2.Ny))
    check_close("Hall sign reversal", r2.effective.rho_xy, -1.0)

    p3 = HallBarParams(Nx=60, Ny=30, p_A=1.0, corr_len_cells=0.0,
                       rho_xx_A=10.0, rho_xy_A=0.0,
                       rho_xx_B=10.0, rho_xy_B=0.0,
                       rho_xx_floor=1e-12, current=1.0,
                       make_figures=false)
    r3 = simulate(p3; phase_A=trues(p3.Nx, p3.Ny))
    check_close("zero Hall response", r3.effective.rho_xy, 0.0; rtol=0.0, atol=1e-8)

    println("Self-checks passed.")
    return nothing
end

function plot_geometry(result)
    p = result.params
    L = p.Nx * p.dx
    W = p.Ny * p.dy
    x1 = result.effective.x1
    x2 = result.effective.x2
    xh = result.effective.xh

    plt = plot(size=(900, 430), aspect_ratio=:equal, legend=false,
               xlim=(-0.12L, 1.12L), ylim=(-0.18W, 1.18W),
               xlabel="x", ylabel="y", title="Four-terminal Hall-bar geometry")
    plot!([0, L, L, 0, 0], [0, 0, W, W, 0], color=:black, lw=2)
    plot!(Shape([0, L, L, 0], [0, 0, W, W]), color=:gray, fillalpha=0.08, linealpha=0)
    plot!([-0.10L, 0], [0.5W, 0.5W], arrow=true, color=:red, lw=3)
    plot!([L, 1.10L], [0.5W, 0.5W], arrow=true, color=:red, lw=3)
    annotate!(-0.08L, 0.58W, text("+I", :red, 10))
    annotate!(1.08L, 0.58W, text("-I", :red, 10))

    scatter!([x1, x2, x1, x2], [W, W, 0, 0], color=:blue, ms=6)
    scatter!([xh, xh], [W, 0], color=:green, ms=7)
    annotate!(0.5 * (x1 + x2), 1.08W, text("longitudinal voltage probes", :blue, 9))
    annotate!(xh + 0.06L, 0.5W, text("Hall voltage probes", :green, 9))
    return plt
end

function plot_phase(result)
    p = result.params
    x = (collect(1:p.Nx) .- 0.5) .* p.dx
    y = (collect(1:p.Ny) .- 0.5) .* p.dy
    z = permutedims(Int.(result.phase_A))
    return heatmap(x, y, z, aspect_ratio=:equal, color=:viridis,
                   xlabel="x", ylabel="y", title="Correlated two-phase map",
                   colorbar_title="phase A")
end

function plot_potential(result)
    p = result.params
    x = (collect(1:p.Nx) .- 0.5) .* p.dx
    y = (collect(1:p.Ny) .- 0.5) .* p.dy
    return heatmap(x, y, permutedims(result.V), aspect_ratio=:equal, color=:balance,
                   xlabel="x", ylabel="y", title="Electric potential V",
                   colorbar_title="V")
end

function plot_current(result)
    p = result.params
    x = (collect(1:p.Nx) .- 0.5) .* p.dx
    y = (collect(1:p.Ny) .- 0.5) .* p.dy
    Jmag = sqrt.(result.Jx.^2 .+ result.Jy.^2)
    plt = heatmap(x, y, permutedims(Jmag), aspect_ratio=:equal, color=:magma,
                  xlabel="x", ylabel="y", title="Current density magnitude",
                  colorbar_title="|J|")

    step = max(4, round(Int, min(p.Nx, p.Ny) / 18))
    ii = collect(1:step:p.Nx)
    jj = collect(1:step:p.Ny)
    xs = Float64[]
    ys = Float64[]
    us = Float64[]
    vs = Float64[]
    for j in jj, i in ii
        push!(xs, (i - 0.5) * p.dx)
        push!(ys, (j - 0.5) * p.dy)
        push!(us, result.Jx[i, j])
        push!(vs, result.Jy[i, j])
    end
    scale = 0.25 * min(p.dx, p.dy) * step / max(maximum(abs.(us)), maximum(abs.(vs)), eps())
    quiver!(xs, ys, quiver=(scale .* us, scale .* vs), color=:white, lw=1.0)
    return plt
end

function save_figures(result)
    HAVE_PLOTS || return String[]
    p = result.params
    mkpath(p.outdir)
    files = String[]

    geometry_file = joinpath(p.outdir, "geometry.png")
    phase_file = joinpath(p.outdir, "phase_map.png")
    potential_file = joinpath(p.outdir, "potential.png")
    current_file = joinpath(p.outdir, "current_density.png")

    savefig(plot_geometry(result), geometry_file)
    savefig(plot_phase(result), phase_file)
    savefig(plot_potential(result), potential_file)
    savefig(plot_current(result), current_file)

    append!(files, [geometry_file, phase_file, potential_file, current_file])
    return files
end

function effective_conductivity_from_resistivity(rho_xx::Float64, rho_xy::Float64)
    denom = rho_xx^2 + rho_xy^2
    denom > eps() || error("Effective resistivity is too close to zero to invert.")
    sigma_xx = rho_xx / denom
    sigma_xy = -rho_xy / denom
    return (sigma_xx=sigma_xx, sigma_xy=sigma_xy)
end

function make_sweep_jobs(base::HallBarParams, sweep::SweepParams)
    jobs = NamedTuple[]
    for (ip, p_A) in enumerate(sweep.p_values)
        for realization in 1:sweep.n_realizations
            seed = base.seed + sweep.seed_stride * (ip - 1) + (realization - 1)
            push!(jobs, (
                p_A = Float64(p_A),
                realization = realization,
                seed = seed,
            ))
        end
    end
    return jobs
end

function run_sweep_job(base::HallBarParams, job)
    local_params = replace_params(base; p_A=job.p_A, seed=job.seed,
                                  make_figures=false)
    result = simulate(local_params)
    eff = result.effective
    avg = result.averaged
    cond = effective_conductivity_from_resistivity(eff.rho_xx, eff.rho_xy)

    return (
        p_A = job.p_A,
        realization = job.realization,
        seed = job.seed,
        phase_fraction_A = result.phase_fraction_A,
        rho_xx_eff = eff.rho_xx,
        rho_xy_eff = eff.rho_xy,
        sigma_xx_eff = cond.sigma_xx,
        sigma_xy_eff = cond.sigma_xy,
        rho_xx_avgEJ = avg.rho_xx,
        rho_xy_avgEJ = avg.rho_xy,
        sigma_xx_avgEJ = avg.sigma_xx,
        sigma_xy_avgEJ = avg.sigma_xy,
        Ex_avg = avg.Ex,
        Ey_avg = avg.Ey,
        Jx_avg = avg.Jx,
        Jy_avg = avg.Jy,
        Rxx = eff.Rxx,
        Rxy = eff.Rxy,
        current_midface = result.current_midface,
        linear_residual = result.linear_residual,
    )
end

function print_sweep_progress(row, done, total)
    @printf("Sweep %d/%d: p_A=%.6f, realization=%d, rho_4t=(%.6g, %.6g), sigma_4t=(%.6g, %.6g)\n",
            done, total, row.p_A, row.realization, row.rho_xx_eff, row.rho_xy_eff,
            row.sigma_xx_eff, row.sigma_xy_eff)
    return nothing
end

function run_fraction_sweep(base::HallBarParams, sweep::SweepParams)
    checked_params(base)
    checked_sweep_params(sweep)

    jobs = make_sweep_jobs(base, sweep)
    total = length(jobs)
    rows = Vector{Any}(undef, total)
    progress_lock = ReentrantLock()
    done = Threads.Atomic{Int}(0)

    if sweep.use_threads && Threads.nthreads() > 1
        @printf("Running sweep with %d Julia threads.\n", Threads.nthreads())
        Threads.@threads :dynamic for idx in eachindex(jobs)
            row = run_sweep_job(base, jobs[idx])
            rows[idx] = row
            n_done = Threads.atomic_add!(done, 1) + 1
            lock(progress_lock)
            try
                print_sweep_progress(row, n_done, total)
            finally
                unlock(progress_lock)
            end
        end
    else
        if sweep.use_threads
            println("Running sweep sequentially. Start Julia with `julia -t auto hall_mixture_2d.jl` to use threads.")
        else
            println("Running sweep sequentially because sweep.use_threads=false.")
        end
        for idx in eachindex(jobs)
            row = run_sweep_job(base, jobs[idx])
            rows[idx] = row
            print_sweep_progress(row, idx, total)
        end
    end

    return rows
end

function mean_sweep_rows(rows)
    ps = sort(unique(row.p_A for row in rows))
    means = NamedTuple[]
    for p_A in ps
        subset = [row for row in rows if row.p_A == p_A]
        mean_field(name) = mean([getfield(row, name) for row in subset])
        push!(means, (
            p_A = p_A,
            n = length(subset),
            phase_fraction_A = mean_field(:phase_fraction_A),
            rho_xx_eff = mean_field(:rho_xx_eff),
            rho_xy_eff = mean_field(:rho_xy_eff),
            sigma_xx_eff = mean_field(:sigma_xx_eff),
            sigma_xy_eff = mean_field(:sigma_xy_eff),
            rho_xx_avgEJ = mean_field(:rho_xx_avgEJ),
            rho_xy_avgEJ = mean_field(:rho_xy_avgEJ),
            sigma_xx_avgEJ = mean_field(:sigma_xx_avgEJ),
            sigma_xy_avgEJ = mean_field(:sigma_xy_avgEJ),
            Ex_avg = mean_field(:Ex_avg),
            Ey_avg = mean_field(:Ey_avg),
            Jx_avg = mean_field(:Jx_avg),
            Jy_avg = mean_field(:Jy_avg),
            Rxx = mean_field(:Rxx),
            Rxy = mean_field(:Rxy),
            current_midface = mean_field(:current_midface),
            linear_residual = mean_field(:linear_residual),
        ))
    end
    return means
end

function csv_value(x::Integer)
    return string(x)
end

function csv_value(x::AbstractFloat)
    return @sprintf("%.12g", x)
end

function write_sweep_csv(rows, filename)
    headers = (:p_A, :realization, :seed, :phase_fraction_A,
               :rho_xx_eff, :rho_xy_eff, :sigma_xx_eff, :sigma_xy_eff,
               :rho_xx_avgEJ, :rho_xy_avgEJ, :sigma_xx_avgEJ, :sigma_xy_avgEJ,
               :Ex_avg, :Ey_avg, :Jx_avg, :Jy_avg,
               :Rxx, :Rxy, :current_midface, :linear_residual)
    open(filename, "w") do io
        println(io, join(string.(headers), ","))
        for row in rows
            println(io, join((csv_value(getfield(row, h)) for h in headers), ","))
        end
    end
    return filename
end

function plot_rho_sweep(rows)
    means = mean_sweep_rows(rows)
    x = [row.rho_xy_eff for row in rows]
    y = [row.rho_xx_eff for row in rows]
    pvals = [row.p_A for row in rows]
    xm = [row.rho_xy_eff for row in means]
    ym = [row.rho_xx_eff for row in means]

    plt = scatter(x, y, marker_z=pvals, color=:viridis, ms=6,
                  markerstrokewidth=0.3, label="realizations",
                  xlabel="effective rho_xy", ylabel="effective rho_xx",
                  title="Effective resistivity sweep",
                  colorbar_title="p_A")
    plot!(xm, ym, color=:black, lw=1.5, alpha=0.6, label="mean")
    scatter!(xm, ym, color=:black, ms=4, label=false)
    return plt
end

function plot_sigma_sweep(rows)
    means = mean_sweep_rows(rows)
    x = [row.sigma_xy_eff for row in rows]
    y = [row.sigma_xx_eff for row in rows]
    pvals = [row.p_A for row in rows]
    xm = [row.sigma_xy_eff for row in means]
    ym = [row.sigma_xx_eff for row in means]

    plt = scatter(x, y, marker_z=pvals, color=:plasma, ms=6,
                  markerstrokewidth=0.3, label="realizations",
                  xlabel="effective sigma_xy", ylabel="effective sigma_xx",
                  title="Effective conductivity sweep",
                  colorbar_title="p_A")
    plot!(xm, ym, color=:black, lw=1.5, alpha=0.6, label="mean")
    scatter!(xm, ym, color=:black, ms=4, label=false)
    return plt
end

function plot_rho_sweep_avgEJ(rows)
    means = mean_sweep_rows(rows)
    x = [row.rho_xy_avgEJ for row in rows]
    y = [row.rho_xx_avgEJ for row in rows]
    pvals = [row.p_A for row in rows]
    xm = [row.rho_xy_avgEJ for row in means]
    ym = [row.rho_xx_avgEJ for row in means]

    plt = scatter(x, y, marker_z=pvals, color=:viridis, ms=6,
                  markerstrokewidth=0.3, label="realizations",
                  xlabel="avg-field rho_xy", ylabel="avg-field rho_xx",
                  title="Grid-averaged resistivity sweep",
                  colorbar_title="p_A")
    plot!(xm, ym, color=:black, lw=1.5, alpha=0.6, label="mean")
    scatter!(xm, ym, color=:black, ms=4, label=false)
    return plt
end

function plot_sigma_sweep_avgEJ(rows)
    means = mean_sweep_rows(rows)
    x = [row.sigma_xy_avgEJ for row in rows]
    y = [row.sigma_xx_avgEJ for row in rows]
    pvals = [row.p_A for row in rows]
    xm = [row.sigma_xy_avgEJ for row in means]
    ym = [row.sigma_xx_avgEJ for row in means]

    plt = scatter(x, y, marker_z=pvals, color=:plasma, ms=6,
                  markerstrokewidth=0.3, label="realizations",
                  xlabel="avg-field sigma_xy", ylabel="avg-field sigma_xx",
                  title="Grid-averaged conductivity sweep",
                  colorbar_title="p_A")
    plot!(xm, ym, color=:black, lw=1.5, alpha=0.6, label="mean")
    scatter!(xm, ym, color=:black, ms=4, label=false)
    return plt
end

function save_sweep_outputs(base::HallBarParams, rows)
    mkpath(base.outdir)
    files = String[]

    csv_file = joinpath(base.outdir, "sweep_results.csv")
    write_sweep_csv(rows, csv_file)
    push!(files, csv_file)

    if HAVE_PLOTS
        rho_file = joinpath(base.outdir, "rho_sweep.png")
        sigma_file = joinpath(base.outdir, "sigma_sweep.png")
        rho_avg_file = joinpath(base.outdir, "rho_sweep_averaged_EJ.png")
        sigma_avg_file = joinpath(base.outdir, "sigma_sweep_averaged_EJ.png")
        savefig(plot_rho_sweep(rows), rho_file)
        savefig(plot_sigma_sweep(rows), sigma_file)
        savefig(plot_rho_sweep_avgEJ(rows), rho_avg_file)
        savefig(plot_sigma_sweep_avgEJ(rows), sigma_avg_file)
        append!(files, [rho_file, sigma_file, rho_avg_file, sigma_avg_file])
    end
    return files
end

function print_summary(result)
    p = result.params
    eff = result.effective
    avg = result.averaged
    println()
    println("Simulation summary")
    println("------------------")
    @printf("Grid: Nx=%d, Ny=%d, dx=%.4g, dy=%.4g\n", p.Nx, p.Ny, p.dx, p.dy)
    @printf("Phase fraction A: requested %.6f, actual %.6f\n", p.p_A, result.phase_fraction_A)
    @printf("Correlation length: %.4g cells\n", p.corr_len_cells)
    @printf("Phase A: rho_xx=%.8g, rho_xy=%.8g\n", p.rho_xx_A, p.rho_xy_A)
    @printf("Phase B: rho_xx=%.8g, rho_xy=%.8g", p.rho_xx_B, p.rho_xy_B)
    if abs(p.rho_xx_B) < p.rho_xx_floor
        @printf("  (solved with rho_xx floor %.3g)", p.rho_xx_floor)
    end
    println()
    @printf("Applied current I: %.8g\n", p.current)
    @printf("Mid-bar current from solved field: %.8g\n", result.current_midface)
    @printf("Linear-system relative residual: %.3e\n", result.linear_residual)
    println()
    @printf("Rxx = %.10g\n", eff.Rxx)
    @printf("Rxy = %.10g\n", eff.Rxy)
    @printf("rho_xx_eff = %.10g\n", eff.rho_xx)
    @printf("rho_xy_eff = %.10g\n", eff.rho_xy)
    println()
    println("Grid-averaged E,J response")
    @printf("<E> = (%.10g, %.10g)\n", avg.Ex, avg.Ey)
    @printf("<J> = (%.10g, %.10g)\n", avg.Jx, avg.Jy)
    @printf("rho_xx_avgEJ = %.10g\n", avg.rho_xx)
    @printf("rho_xy_avgEJ = %.10g\n", avg.rho_xy)
    @printf("sigma_xx_avgEJ = %.10g\n", avg.sigma_xx)
    @printf("sigma_xy_avgEJ = %.10g\n", avg.sigma_xy)
    println()
end

function print_sweep_summary(rows)
    means = mean_sweep_rows(rows)
    println()
    println("p_A sweep summary")
    println("-----------------")
    @printf("Total simulations: %d\n", length(rows))
    println("Mean over realizations at each p_A:")
    println("Four-terminal values:")
    println("p_A, rho_xx_eff, rho_xy_eff, sigma_xx_eff, sigma_xy_eff")
    for row in means
        @printf("%.6f, %.10g, %.10g, %.10g, %.10g\n",
                row.p_A, row.rho_xx_eff, row.rho_xy_eff,
                row.sigma_xx_eff, row.sigma_xy_eff)
    end
    println()
    println("Grid-averaged E,J values:")
    println("p_A, rho_xx_avgEJ, rho_xy_avgEJ, sigma_xx_avgEJ, sigma_xy_avgEJ")
    for row in means
        @printf("%.6f, %.10g, %.10g, %.10g, %.10g\n",
                row.p_A, row.rho_xx_avgEJ, row.rho_xy_avgEJ,
                row.sigma_xx_avgEJ, row.sigma_xy_avgEJ)
    end
    println()
    return nothing
end

function format_wall_time(seconds::Real)
    total = round(Int, seconds)
    hours = div(total, 3600)
    minutes = div(total % 3600, 60)
    secs = total % 60
    return @sprintf("%02d:%02d:%02d", hours, minutes, secs)
end

function main()
    t0 = time()
    p = HallBarParams()
    sweep = SweepParams()
    try
        run_self_checks()

        println("Running random two-phase Hall-bar simulation...")
        result = simulate(p)
        print_summary(result)

        if p.make_figures
            files = save_figures(result)
            if !isempty(files)
                println("Saved single-run figures:")
                for f in files
                    println("  ", f)
                end
            end
        end

        println()
        println("Running phase-fraction sweep...")
        sweep_rows = run_fraction_sweep(p, sweep)
        print_sweep_summary(sweep_rows)

        sweep_files = save_sweep_outputs(p, sweep_rows)
        if !isempty(sweep_files)
            println("Saved sweep outputs:")
            for f in sweep_files
                println("  ", f)
            end
        end

        return (single=result, sweep=sweep_rows)
    finally
        elapsed = time() - t0
        @printf("\nTotal wall time: %s (%.3f s)\n", format_wall_time(elapsed), elapsed)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
