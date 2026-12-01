import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Filtrácia vo frekvenčnej oblasti: ideálny vs Gaussov vs Butterworthov LPF, ringing a fáza vs amplitúda v 2D DFT

    **Číslicové spracovanie obrazu – semestrálne zadanie** · autor: Matej Holarek
    """)


@app.cell
def _():
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    from skimage import data, transform, color

    # Referencie: používame ich IBA na porovnanie v 2.4. Jadro (FFT, filtre, pipeline) je vlastné.
    from skimage.filters import butterworth as sk_butterworth
    from scipy.ndimage import fourier_gaussian, gaussian_filter

    # '%matplotlib inline' command supported automatically in marimo
    plt.rcParams.update({"figure.dpi": 100, "image.cmap": "gray", "font.size": 10,
                         "axes.titlesize": 10, "axes.grid": False})
    return (
        color,
        data,
        fourier_gaussian,
        gaussian_filter,
        np,
        plt,
        sk_butterworth,
        time,
        transform,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 1. Teória

    ## 1.1 2D diskrétna Fourierova transformácia (DFT)

    **Základná myšlienka.** Každý obraz sa dá poskladať ako súčet jednoduchých vlnových vzorov: pruhov rôznej hustoty, smeru a sily. Je to podobné ako pri hudbe, kde sa akord skladá z jednotlivých tónov. DFT zistí, **ktoré pruhy** obraz obsahuje a **ako silno**. Obraz $f(x,y)$ s rozmermi $M\times N$ sa takto rozloží na súčet 2D vĺn:

    $$F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x,y)\,e^{-j2\pi\left(\frac{ux}{M}+\frac{vy}{N}\right)},\qquad
    f(x,y)=\frac{1}{MN}\sum_{u=0}^{M-1}\sum_{v=0}^{N-1} F(u,v)\,e^{+j2\pi\left(\frac{ux}{M}+\frac{vy}{N}\right)}$$

    Prvý vzorec obraz rozloží na vlny, druhý ho z vĺn naspäť poskladá. Obe operácie sú bezstratové.

    $F(u,v)$ je komplexné, preto ho zapisujeme ako **amplitúdu a fázu**:

    $$F(u,v)=|F(u,v)|\,e^{j\varphi(u,v)}$$

    * $|F|$ hovorí, **koľko** vlny danej frekvencie v obraze je,
    * $\varphi$ hovorí, **kde** sa vlna začína (ako je posunutá).

    Pre reálny obraz platí hermitovská symetria $F(-u,-v)=\overline{F(u,v)}$, takže spektrum je stredovo symetrické.

    **Frekvencia v jednotkách cyklov/pixel.** Index $u$ zodpovedá frekvencii $f_x=u/N$ (pre $u\ge N/2$ sa berie $u-N$). Ďalej používame
    $D(u,v)=\sqrt{f_x^2+f_y^2}$. Nyquistova frekvencia je $0{,}5$ cyklu/pixel, preto $D_0\in(0;\,0{,}5]$.

    **Separabilita.** Jadro $e^{-j2\pi(\cdot)}$ sa rozkladá na súčin. 2D DFT je teda 1D DFT po riadkoch a potom po stĺpcoch, v maticovom zápise $F=W_M\,f\,W_N$, kde $W_{kn}=e^{-j2\pi kn/N}$. Presne takto ju implementujeme v §2.1.

    ## 1.2 Konvolučná veta a filtrácia vo frekvenčnej oblasti

    **Čo je filtrácia.** V obrazovej oblasti sa filter aplikuje ako *konvolúcia*: každý pixel sa nahradí váženým súčtom svojho okolia. Konvolučná veta hovorí, že to isté sa vo frekvenčnej oblasti dá urobiť **obyčajným násobením**:

    $$g(x,y)=(h\circledast f)(x,y)\quad\Longleftrightarrow\quad G(u,v)=H(u,v)\,F(u,v)$$

    Postup: $f\;\to\;F=\mathrm{DFT}\{f\}\;\to\;G=H\cdot F\;\to\;g=\mathrm{DFT}^{-1}\{G\}$.
    $H(u,v)$ je **prenosová funkcia** filtra. Jej inverzná transformácia $h=\mathrm{DFT}^{-1}\{H\}$ je **PSF** (impulzná odozva): to, čo filter spraví s jedným bodom.

    > **Pozor – kruhová konvolúcia.** DFT predpokladá periodický obraz, takže súčin $H\cdot F$ zodpovedá *kruhovej* konvolúcii. Obsah pri pravom okraji sa potom „rozmaže“ aj na ľavý okraj. Preto obraz pred filtráciou rozšírime (padding) a po filtrácii orežeme. Uvidíš to v §3.1.

    ## 1.3 Tri dolnopriepustné filtre

    | filter | $H(D)$ | hodnota v $D_0$ | PSF $h(x,y)$ |
    |---|---|---|---|
    | **Ideálny** | $1$ pre $D\le D_0$, inak $0$ | skok $1\to0$ | $\dfrac{D_0}{r}J_1(2\pi D_0 r)$ (jinc, osciluje) |
    | **Gaussov** | $e^{-D^2/(2D_0^2)}$ | $e^{-1/2}\approx0{,}607$ | $2\pi D_0^2\,e^{-2\pi^2D_0^2 r^2}$ (Gauss) |
    | **Butterworthov** (rád $n$) | $\dfrac{1}{1+(D/D_0)^{2n}}$ | $0{,}5$ | pre $n=1$ nezáporná, pre $n\ge2$ oscilujúca |

    Poznámka: definícia „medznej frekvencie“ $D_0$ nie je pre všetky tri filtre rovnaká, hodnota $H(D_0)$ je iná. Pri porovnávaní to treba mať na pamäti.

    **Súvislosť s priestorovou oblasťou.** Gaussov $H$ zodpovedá Gaussovmu rozmazaniu so štandardnou odchýlkou
    $$\sigma=\frac{1}{2\pi D_0}\ \text{[pixel]},$$
    takže *vyššia* medzná frekvencia znamená *menšie* rozmazanie. Pre $n\to\infty$ Butterworth konverguje k ideálnemu filtru, pre $n=1$ je najmäkší.

    ## 1.4 Ringing a Gibbsov jav

    **Čo je ringing.** Ringing sú „duchovia“ okolo ostrých hrán: tesne pri hrane sa objavia svetlé a tmavé vlnky, ktoré v pôvodnom obraze neboli.

    **Prečo vzniká.** Ostrá hrana sa dá poskladať len z veľmi veľa vĺn, vrátane najjemnejších. Ideálny filter všetky vlny nad $D_0$ náhle odreže, zostane teda neúplný súčet vĺn, ktorý hranu nevie presne zložiť. Okolo hrany „preskočí“ a rozkmitá sa (Gibbsov jav). Zodpovedá tomu PSF so zápornými lalokmi ($\mathrm{sinc}$/$\mathrm{jinc}$). Ideálny filter v 1D aplikovaný na jednotkový skok dá

    $$s(x)=\frac12+\frac1\pi\,\mathrm{Si}(2\pi D_0 x).$$

    Je to zvlnená krivka s **prekmitom ≈ 8,95 % výšky skoku**. Hrana vysoká 1 sa teda krátko vyšplhá na ≈ 1,09. Tento prekmit *nezávisí od $D_0$*. Od $D_0$ závisí len **perióda** zvlnenia, $\approx 1/D_0$ pixelov: vyššie $D_0$ dáva hustejšie a užšie vlnky, ktoré sú ale rovnako vysoké.

    Rovná hrana v obraze má spektrum len na osi $f_y=0$, kde $D=|f_x|$, takže 2D radiálny filter sa na nej správa presne ako 1D filter. Preto sa dá prekmit merať v 1D.

    **Prečo Gaussov filter nezvoní.** Jeho PSF je všade kladná, výstup je teda vážený priemer okolia a nemôže vyjsť mimo rozsahu $[\min f,\max f]$.

    ## 1.5 Fáza vs. amplitúda

    Veta o posune: $f(x-x_0,\,y-y_0)\ \longleftrightarrow\ F(u,v)\,e^{-j2\pi\left(\frac{ux_0}{M}+\frac{vy_0}{N}\right)}$.
    Posun obrazu zmení **iba fázu**, amplitúda ostáva rovnaká. Amplitúda teda nenesie informáciu o tom, *kde* čo v obraze je. Hrany a objekty vznikajú tam, kde sa fázy mnohých frekvencií „zarovnajú“.

    Výmena fáz dvoch obrazov $A$ a $B$:

    $$G_{A|B}(u,v)=|F_A(u,v)|\,e^{j\varphi_B(u,v)}$$

    Oppenheim a Lim (1981) ukázali, že výsledok sa podobá na $B$, teda na obraz, z ktorého je fáza. Pri rekonštrukcii je dôležitejšia fáza než amplitúda.

    ## 1.6 Rýchla Fourierova transformácia (Cooley–Tukey, radix-2)

    Priamy výpočet DFT dĺžky $N$ stojí $O(N^2)$. Rozdelením na párne $E[k]$ a nepárne $O[k]$ vzorky ($N$ je mocnina dvojky) dostaneme

    $$X[k]=E[k]+W_N^{k}\,O[k],\qquad X[k+\tfrac N2]=E[k]-W_N^{k}\,O[k],\qquad W_N=e^{-j2\pi/N},\ \ k=0,\dots,\tfrac N2-1$$

    Rekurzia dáva zložitosť $O(N\log_2 N)$. My ju implementujeme iteratívne a vektorizovane (bit-reversal + $\log_2N$ „motýlikových“ krokov).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 2. Ukážka: ako metóda funguje

    ## 2.1 Vlastná 2D FFT (jadro metódy)

    Nižšie je vlastná radix-2 FFT. Funguje pre dĺžky, ktoré sú mocninou dvojky, preto pracujeme s obrazmi $256\times256$ a padding rozširuje na $512\times512$. Okamžite ju overíme proti `np.fft` a proti definícii DFT.
    """)


@app.cell
def _(mo, np):
    # ------------------------------------------------------------------ vlastná FFT
    def _bitrev(n):
        """Permutácia indexov s obrátenými bitmi (pre iteratívny Cooley-Tukey)."""
        bits = int(np.log2(n)); idx = np.arange(n); rev = np.zeros(n, dtype=int)
        for b in range(bits):
            rev |= ((idx >> b) & 1) << (bits - 1 - b)
        return rev

    def fft1(x, axis=-1, inverse=False):
        """1D radix-2 FFT pozdĺž osi `axis`. Vektorizované cez ostatné osi."""
        x = np.moveaxis(np.asarray(x, dtype=complex), axis, -1)
        N = x.shape[-1]
        assert N & (N - 1) == 0, "dĺžka musí byť mocnina dvojky"
        lead = x.shape[:-1]
        x = x[..., _bitrev(N)]
        sign = 1 if inverse else -1
        size = 2
        while size <= N:                                   # log2(N) krokov
            half = size // 2
            x = x.reshape(*lead, N // size, size)          # bloky veľkosti `size`
            w = np.exp(sign * 2j * np.pi * np.arange(half) / size)   # W_size^k
            even, odd = x[..., :half], x[..., half:] * w
            x = np.concatenate([even + odd, even - odd], axis=-1)    # motýlik
            size *= 2
        x = x.reshape(*lead, N)
        if inverse:
            x = x / N
        return np.moveaxis(x, -1, axis)

    def fft2(f):  return fft1(fft1(f, axis=1), axis=0)                          # separabilita
    def ifft2(F): return fft1(fft1(F, axis=1, inverse=True), axis=0, inverse=True)

    def dft_matrix(N):
        """Definícia DFT ako matica W_kn = exp(-j 2 pi k n / N) (iba na overenie)."""
        k = np.arange(N)
        return np.exp(-2j * np.pi * np.outer(k, k) / N)

    def freq(n):
        """Frekvencie v cykloch/pixel v poradí, v akom ich vracia DFT: 0, 1/n, ..., -1/n."""
        k = np.arange(n)
        return np.where(k < n / 2, k, k - n) / n

    def grid(M, N):
        """Radiálna frekvencia D(u,v) = sqrt(fx^2+fy^2) pre pole M x N (nepresunuté, DC v [0,0])."""
        return np.sqrt(freq(M)[:, None] ** 2 + freq(N)[None, :] ** 2)

    mo.show_code()
    return dft_matrix, fft1, fft2, freq, grid, ifft2


@app.cell
def _(data, dft_matrix, fft2, ifft2, np, time, transform):
    # ------------------------------------------------------------------ overenie FFT
    _rng = np.random.default_rng(0)
    t = _rng.random((64, 64))
    W64 = dft_matrix(64)
    print('Vlastná FFT vs. definícia (maticový zápis W f W), 64x64:   max chyba = %.2e' % np.abs(fft2(t) - W64 @ t @ W64).max())
    cam_test = transform.resize(data.camera(), (256, 256), anti_aliasing=True)
    Fown, Fref = (fft2(cam_test), np.fft.fft2(cam_test))
    print('Vlastná FFT vs. np.fft.fft2, 256x256:                    max chyba = %.2e (max |F| = %.1e)' % (np.abs(Fown - Fref).max(), np.abs(Fref).max()))
    print('Spätná transformácia ifft2(fft2(f)) vs. f:               max chyba = %.2e' % np.abs(ifft2(Fown).real - cam_test).max())

    def best_time(fn, reps=5):
        ts = []
        for _ in range(reps):
            a = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - a)
        return min(ts) * 1000.0
    print('\nČas 256x256 [ms]:  vlastná FFT = %.1f,  np.fft.fft2 = %.2f,  maticová DFT (W f W) = %.1f' % (best_time(lambda: fft2(cam_test)), best_time(lambda: np.fft.fft2(cam_test)), best_time(lambda: dft_matrix(256) @ cam_test @ dft_matrix(256))))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.2 Filtre a celý filtračný reťazec

    Vstupy sú $D(u,v)$ a $D_0$, výstupom je $H(u,v)$. Reťazec: **padding → FFT → $H\cdot F$ → IFFT → orezanie**.
    """)


@app.cell
def _(color, data, fft2, grid, ifft2, mo, np, transform):
    # ------------------------------------------------------------------ prenosové funkcie
    def H_ideal(D, D0):        return (D <= D0).astype(float)
    def H_gauss(D, D0):        return np.exp(-D**2 / (2 * D0**2))
    def H_butter(D, D0, n):    return 1.0 / (1.0 + (D / D0) ** (2 * n))

    def make_H(kind, D, D0, n=2):
        if kind == "ideal": return H_ideal(D, D0)
        if kind == "gauss": return H_gauss(D, D0)
        if kind == "butter": return H_butter(D, D0, n)
        raise ValueError(kind)

    # ------------------------------------------------------------------ filtračný reťazec
    def pad_image(f, mode):
        """Rozšírenie obrazu na 2M x 2N. mode: 'none' | 'zero' | 'reflect'. Vracia (obraz, rez pre orezanie)."""
        M, N = f.shape
        if mode == "none":
            return f, (slice(0, M), slice(0, N))
        pm, pn = M // 2, N // 2
        fp = np.pad(f, ((pm, pm), (pn, pn)), mode="constant" if mode == "zero" else "reflect")
        return fp, (slice(pm, pm + M), slice(pn, pn + N))

    def lowpass(f, kind, D0, n=2, pad="reflect"):
        fp, crop = pad_image(f, pad)
        D = grid(*fp.shape)
        G = fft2(fp) * make_H(kind, D, D0, n)       # G = H . F
        return np.real(ifft2(G))[crop]

    # ------------------------------------------------------------------ testovacie obrazy (256 x 256, [0, 1])
    S = 256
    def build_images():
        cam = transform.resize(data.camera(), (S, S), anti_aliasing=True)
        ast = transform.resize(color.rgb2gray(data.astronaut()), (S, S), anti_aliasing=True)
        band = np.full((S, S), 0.2); band[:, 64:192] = 0.8                   # čistá hrana (na meranie ringingu)
        yy, xx = np.mgrid[:S, :S]
        shapes = np.full((S, S), 0.15)
        shapes[40:110, 40:110] = 0.9
        shapes[(yy - 170) ** 2 + (xx - 175) ** 2 < 55 ** 2] = 0.6
        shapes[200:206, 20:230] = 1.0
        return {"camera": cam, "astronaut": ast, "hrana (pás)": band, "tvary": shapes}
    IMAGES = build_images()

    def show01(a, lo=0.5, hi=99.5):
        """Robustné zobrazenie: orezanie percentilov (kvôli obrazom po manipulácii spektra)."""
        l, h = np.percentile(a, [lo, hi]); return np.clip((a - l) / (h - l + 1e-12), 0, 1)

    def logspec(F):
        return np.log1p(np.abs(np.fft.fftshift(F)))

    mo.show_code()
    return (
        H_butter,
        H_gauss,
        H_ideal,
        IMAGES,
        logspec,
        lowpass,
        make_H,
        pad_image,
        show01,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 Reťazec krok za krokom

    Butterworthov filter ($D_0=0{,}08$, $n=2$) na obraze `camera`. Spektrum je zobrazené v logaritmickej škále ($\log(1+|F|)$) a so stredom v strede obrázka (`fftshift`).
    """)


@app.cell
def _(H_butter, IMAGES, fft2, grid, ifft2, logspec, mo, np, pad_image, plt):
    _f = IMAGES['camera']
    _D0, _n = (0.08, 2)
    _fp, _crop = pad_image(_f, 'reflect')
    Fp = fft2(_fp)
    _Dg = grid(*_fp.shape)
    H = H_butter(_Dg, _D0, _n)
    gp = np.real(ifft2(Fp * H))
    ext = [-0.5, 0.5, 0.5, -0.5]
    _fig, _ax = plt.subplots(2, 3, figsize=(18, 12))
    _ax[0, 0].imshow(_fp, vmin=0, vmax=1)
    _ax[0, 0].set_title('1) obraz po paddingu (zrkadlovom), 512x512')
    _ax[0, 1].imshow(logspec(Fp), extent=ext)
    _ax[0, 1].set_title('2) $\\log(1+|F(u,v)|)$')
    _ax[0, 2].imshow(np.fft.fftshift(H), extent=ext, vmin=0, vmax=1)
    _ax[0, 2].set_title(f'3) $H(u,v)$, Butterworth $D_0$={_D0}, n={_n}')
    _ax[1, 0].imshow(logspec(Fp * H), extent=ext)
    _ax[1, 0].set_title('4) $\\log(1+|H\\cdot F|)$')
    _ax[1, 1].imshow(gp, vmin=0, vmax=1)
    _ax[1, 1].set_title('5) $\\mathrm{IFFT}$ (celé 512x512)')
    _ax[1, 2].imshow(gp[_crop], vmin=0, vmax=1)
    _ax[1, 2].set_title('6) orezanie na pôvodný rozmer')
    for _a in (_ax[0, 1], _ax[0, 2], _ax[1, 0]):
        _a.set_xlabel('$f_x$ [cyklov/pixel]')
        _a.set_ylabel('$f_y$ [cyklov/pixel]')
    for _a in (_ax[0, 0], _ax[1, 1], _ax[1, 2]):
        _a.set_xlabel('x [px]')
        _a.set_ylabel('y [px]')
    plt.tight_layout()
    mo.output.append(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.4 Porovnanie s knižnicou / referenciou

    Naše filtre a vlastnú FFT porovnávame s:

    * **Butterworth:** `skimage.filters.butterworth(..., npad=0, squared_butterworth=True)`,
    * **Gauss:** `scipy.ndimage.fourier_gaussian` (frekvenčná oblasť, $\sigma=1/(2\pi D_0)$) a `scipy.ndimage.gaussian_filter(mode='wrap')` (priestorová oblasť),
    * **Ideálny LPF:** knižnica ho nemá, preto referenciou je ten istý filter vypočítaný cez `np.fft.fft2/ifft2`. Overuje sa tak najmä vlastná FFT.

    Padding vypíname (`pad="none"`), lebo knižničné funkcie tiež pracujú periodicky.
    """)


@app.cell
def _(
    H_ideal,
    IMAGES,
    fourier_gaussian,
    gaussian_filter,
    grid,
    lowpass,
    mo,
    np,
    plt,
    sk_butterworth,
):
    _f = IMAGES["camera"]; _D0, _n = 0.08, 2; _sigma = 1 / (2 * np.pi * _D0)
    _Dg = grid(*_f.shape)

    _mine = {
        "Butterworth (n=2)": lowpass(_f, "butter", _D0, _n, pad="none"),
        "Gauss":             lowpass(_f, "gauss",  _D0,     pad="none"),
        "Ideálny":           lowpass(_f, "ideal",  _D0,     pad="none"),
    }
    _refs = {
        "Butterworth (n=2)": ("skimage.filters.butterworth",
                              sk_butterworth(_f, cutoff_frequency_ratio=_D0, high_pass=False, order=_n, npad=0)),
        "Gauss":             ("scipy fourier_gaussian",
                              np.real(np.fft.ifft2(fourier_gaussian(np.fft.fft2(_f), _sigma)))),
        "Ideálny":           ("np.fft (rovnaká maska)",
                              np.real(np.fft.ifft2(np.fft.fft2(_f) * H_ideal(_Dg, _D0)))),
    }
    _fig, _ax = plt.subplots(3, 4, figsize=(19, 13.5))
    _rows = []
    for _i, _k in enumerate(_mine):
        _d = np.abs(_mine[_k] - _refs[_k][1]); _rows.append((_k, _refs[_k][0], _d.max(), np.sqrt((_d ** 2).mean())))
        _ax[_i, 0].imshow(_f, vmin=0, vmax=1);                  _ax[_i, 0].set_title("vstup (camera)")
        _ax[_i, 1].imshow(_mine[_k], vmin=0, vmax=1);           _ax[_i, 1].set_title(f"VLASTNÝ výsledok: {_k}")
        _ax[_i, 2].imshow(_refs[_k][1], vmin=0, vmax=1);        _ax[_i, 2].set_title(f"KNIŽNICA: {_refs[_k][0]}", fontsize=11)
        _im = _ax[_i, 3].imshow(_d, cmap="magma", vmin=0, vmax=max(_d.max(), 1e-16))
        _ax[_i, 3].set_title(f"rozdiel |vlastný − knižnica|\nmax = {_d.max():.1e}", fontsize=12); plt.colorbar(_im, ax=_ax[_i, 3], fraction=0.046)
    for _a in _ax.ravel(): _a.set_xticks([]); _a.set_yticks([])
    plt.tight_layout(); plt.close(_fig)
    _d2 = np.abs(_mine["Gauss"] - gaussian_filter(_f, _sigma, mode="wrap", truncate=8))
    _tab = "| filter | referencia | max \\|chyba\\| | RMSE |\n|---|---|---|---|\n" + "\n".join(
        f"| {r[0]} | {r[1]} | {r[2]:.1e} | {r[3]:.1e} |" for r in _rows) + \
        f"\n| Gauss | `scipy gaussian_filter(mode='wrap', truncate=8)` (priestor) | {_d2.max():.1e} | {np.sqrt((_d2**2).mean()):.1e} |"
    mo.vstack([_fig, mo.md(
        f"D₀ = {_D0} cyklu/px, σ = 1/(2π·D₀) = {_sigma:.2f} px, rozsah obrazu [0, 1].\n\n" + _tab +
        "\n\n**Ako to čítať:** tretí stĺpec (rozdiel) nie je „nula“, ale zaokrúhľovací šum rádu 10⁻¹⁵, čo je presnosť 64-bitového čísla. "
        "Obrazy vedľa seba (stĺpce 2 a 3) sú vizuálne nerozoznateľné. Rozdielový obraz **nemá žiadnu štruktúru** (žiadne hrany ani vzor): "
        "keby bol vzorec zlý, rozdiel by mal tvar hrán obrazu (pozri §2.4.2). Voči priestorovému `gaussian_filter` je chyba ~10⁻¹¹, "
        "lebo jeho jadro je orezané na ±8σ."
    )])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Výsledok:** rozdiel voči knižniciam je na úrovni strojovej presnosti ($\sim10^{-15}$ pri $f\in[0,1]$). Rozdielový obraz je teda iba zaokrúhľovací šum bez štruktúry. Voči priestorovému `gaussian_filter` je chyba $\sim10^{-11}$, lebo jeho jadro je orezané na $\pm8\sigma$.

    Zhoda potvrdzuje, že (i) naša FFT, (ii) vzorce $H(u,v)$ a (iii) použitá definícia frekvencie (cykly/pixel) sú správne.

    ## 2.5 Fáza vs. amplitúda: ukážka

    Pre obraz $A$ zachováme len amplitúdu (fáza = 0), len fázu (amplitúda = 1) alebo amplitúdu s náhodnou fázou. Nakoniec vymeníme fázy dvoch obrazov.
    """)


@app.cell
def _(IMAGES, fft2, ifft2, logspec, mo, np, plt, show01):
    A, B = (IMAGES['camera'], IMAGES['astronaut'])
    FA, FB = (fft2(A), fft2(B))
    _rng = np.random.default_rng(1)
    phi_rand = np.angle(fft2(_rng.standard_normal(A.shape)))  # fáza z bieleho šumu (hermitovská, takže výsledok je reálny)
    amp_only = np.fft.fftshift(np.real(ifft2(np.abs(FA))))
    phase_only = np.real(ifft2(np.exp(1j * np.angle(FA))))  # fáza = 0
    amp_rand = np.real(ifft2(np.abs(FA) * np.exp(1j * phi_rand)))  # |F| = 1
    A_ampB_phi = np.real(ifft2(np.abs(FA) * np.exp(1j * np.angle(FB))))
    B_ampA_phi = np.real(ifft2(np.abs(FB) * np.exp(1j * np.angle(FA))))  # amplitúda A, fáza B
    _fig, _ax = plt.subplots(2, 4, figsize=(18, 7))  # amplitúda B, fáza A
    _ax[0, 0].imshow(A, vmin=0, vmax=1)
    _ax[0, 0].set_title('A (pôvodný)')
    _ax[0, 1].imshow(logspec(FA), extent=[-0.5, 0.5, 0.5, -0.5])
    _ax[0, 1].set_title('$\\log(1+|F_A|)$')
    _ax[0, 2].imshow(show01(amp_only, 1, 99.9))
    _ax[0, 2].set_title('len amplitúda ($\\varphi=0$)')
    _ax[0, 3].imshow(show01(phase_only))
    _ax[0, 3].set_title('len fáza ($|F|=1$)')
    _ax[1, 0].imshow(show01(amp_rand))
    _ax[1, 0].set_title('amplitúda A + náhodná fáza')
    _ax[1, 1].imshow(B, vmin=0, vmax=1)
    _ax[1, 1].set_title('B (pôvodný)')
    _ax[1, 2].imshow(show01(A_ampB_phi))
    _ax[1, 2].set_title('$|F_A|\\,e^{j\\varphi_B}$ (amplitúda A, fáza B)')
    _ax[1, 3].imshow(show01(B_ampA_phi))
    _ax[1, 3].set_title('$|F_B|\\,e^{j\\varphi_A}$ (amplitúda B, fáza A)')
    for _a in _ax.ravel():
        _a.set_xticks([])
        _a.set_yticks([])
    _ax[0, 1].set_xlabel('$f_x$')
    _ax[0, 1].set_ylabel('$f_y$')
    plt.tight_layout()
    mo.output.append(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Čo vidíme:** amplitúda bez fázy je nečitateľná škvrna, fáza bez amplitúdy (len $\varphi$) zachová hrany a kontúry. Pri výmene fáz je výsledok *„obraz, z ktorého je fáza“*; amplitúda dodáva len celkový frekvenčný charakter (kontrast, jemnú textúru).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 3. Interaktívna časť

    ## 3.1 Prieskumník filtrov: typ, $D_0$, rád $n$, padding

    Šesť panelov: pôvodný a filtrovaný obraz, $H(u,v)$ s kružnicou $D_0$, **profil jedným riadkom**, **PSF** (červeno sú záporné laloky) a radiálny profil $H(D)$ (sivo ostatné dva filtre na porovnanie).
    V nadpise je **prekmit** (o koľko % dynamického rozsahu vstupu prekročí výstup jeho maximum) a **podkmit** (to isté pre minimum).

    **Skús najprv predpovedať, potom overiť:**
    1. `hrana (pás)`, *Ideálny*, $D_0$: $0{,}05\to0{,}2$. Zmenší sa prekmit? Zmení sa perióda zvlnenia?
    2. *Butterworthov*, posúvaj $n$ od 1 do 20. Pri akom $n$ ringing úplne zmizne a kam smeruje prekmit pre veľké $n$?
    3. *Gaussov* pri akomkoľvek $D_0$. Je tam prekmit? Prečo?
    4. `camera`, *Ideálny*, $D_0=0{,}1$: prepni **padding** medzi *bez*, *nulový*, *zrkadlový* a pozri okraje obrazu.
    """)


@app.cell
def _(IMAGES, fft2, grid, ifft2, make_H, np, pad_image, plt):
    _SPEC = {}
    def get_spec(name, pad):
        """Spektrum obrazu sa počíta raz pre dvojicu (obraz, padding); pri posúvaní D0 sa nemení."""
        key = (name, pad)
        if key not in _SPEC:
            fp, crop = pad_image(IMAGES[name], pad)
            _SPEC[key] = (fft2(fp), crop, fp.shape)
        return _SPEC[key]

    LABEL = {"ideal": "Ideálny", "gauss": "Gaussov", "butter": "Butterworthov"}

    def _note(kind, n, pad):
        t = {
         "ideal": "**Ideálny LPF.** Ostrý zrez v $H$ ⇒ PSF je jinc so zápornými lalokmi (červené časti v grafe PSF) ⇒ okolo hrán „zvoní“. "
                  "Prekmit je ≈ 9 % výšky hrany a **nezávisí od $D_0$**, od $D_0$ závisí len perióda zvlnenia ≈ $1/D_0$ px.",
         "gauss": "**Gaussov LPF.** PSF je kladná, výstup je vážený priemer okolia ⇒ nemôže vyjsť mimo rozsahu vstupu, prekmit je 0 "
                  "(zvyšok je numerický šum). Cena: hrany sa rozmažú bez ostrého zrezu spektra.",
         "butter": f"**Butterworth, n = {n}.** Pre n = 1 je PSF nezáporná ⇒ žiadny ringing. S rastúcim n sa $H$ blíži k ideálnemu zrezu, "
                   "PSF dostáva záporné laloky a prekmit rastie k ≈ 9 % (n = 2: ≈ 3 %, n = 4: ≈ 7 %, n = 10: ≈ 8 %).",
        }[kind]
        p = {"none": "  \n**Bez paddingu:** DFT je kruhová, takže obsah pri jednom okraji presakuje na opačný (pozri okraje).",
             "zero": "  \n**Nulový padding:** vzniká umelá hrana obraz → čierna, preto tmavnutie a ringing pri okrajoch.",
             "reflect": "  \n**Zrkadlový padding:** bez umelej hrany na okraji, zvyčajne najčistejší výsledok."}[pad]
        return t + p

    def explorer(name, kind, D0, n, pad):
        f = IMAGES[name]
        F, crop, shape = get_spec(name, pad)
        H = make_H(kind, grid(*shape), D0, n)
        g = np.real(ifft2(F * H))[crop]
        # PSF = IFFT{H} na mriežke 512x512 (dosť jemnej na zobrazenie)
        h = np.fft.fftshift(np.real(ifft2(make_H(kind, grid(512, 512), D0, n))))
        xs = np.arange(-40, 41); hx = h[256, 256 + xs]
        rngv = f.max() - f.min()
        over, under = (g.max() - f.max()) / rngv * 100, (f.min() - g.min()) / rngv * 100

        fig, ax = plt.subplots(2, 3, figsize=(18, 8))
        ax[0,0].imshow(f, vmin=0, vmax=1);  ax[0,0].set_title("pôvodný obraz")
        ax[0,1].imshow(np.clip(g, 0, 1), vmin=0, vmax=1); ax[0,1].set_title("filtrovaný obraz (orezané na [0,1])")
        ax[0,2].imshow(np.fft.fftshift(H), extent=[-.5, .5, .5, -.5], vmin=0, vmax=1)
        ax[0,2].add_patch(plt.Circle((0, 0), D0, fill=False, ls="--", color="tab:red"))
        ax[0,2].set_title(r"$H(u,v)$ a kružnica $D_0$"); ax[0,2].set_xlabel("$f_x$ [cyklov/pixel]"); ax[0,2].set_ylabel("$f_y$ [cyklov/pixel]")
        for a in ax[0,:2]: a.set_xlabel("x [px]"); a.set_ylabel("y [px]")

        r = f.shape[0] // 2
        ax[1,0].plot(f[r], color="0.55", label="pôvodný"); ax[1,0].plot(g[r], color="tab:blue", label="filtrovaný")
        ax[1,0].axhline(f.max(), color="0.8", ls=":"); ax[1,0].axhline(f.min(), color="0.8", ls=":")
        ax[1,0].set_title(f"profil riadkom y = {r}"); ax[1,0].set_xlabel("x [px]"); ax[1,0].set_ylabel("intenzita"); ax[1,0].legend(loc="upper right", fontsize=8)

        ax[1,1].plot(xs, hx, color="k", lw=1)
        ax[1,1].fill_between(xs, hx, 0, where=hx < 0, color="tab:red", alpha=0.6, label="záporné laloky")
        ax[1,1].axhline(0, color="0.6", lw=0.8)
        ax[1,1].set_title("PSF h(x, 0): reakcia na jeden bod"); ax[1,1].set_xlabel("x [px]"); ax[1,1].set_ylabel("h"); ax[1,1].legend(fontsize=8)

        Dr = np.linspace(0, 0.5, 600)
        for k in LABEL:
            Hk = make_H(k, Dr, D0, n)
            ax[1,2].plot(Dr, Hk, lw=2.5 if k == kind else 0.8, color="tab:blue" if k == kind else "0.6",
                         label=LABEL[k] if k != "butter" else f"Butterworthov (n={n})")
        ax[1,2].axvline(D0, color="tab:red", ls="--", lw=0.8)
        ax[1,2].set_title("radiálny profil $H(D)$"); ax[1,2].set_xlabel("D [cyklov/pixel]"); ax[1,2].set_ylabel("H"); ax[1,2].legend(fontsize=8)

        fig.suptitle(f"{LABEL[kind]} LPF, D₀ = {D0:.3f} cykl/px (Gaussov ekvivalent σ ≈ {1/(2*np.pi*D0):.1f} px)   |   "
                     f"prekmit +{over:.1f} %, podkmit −{under:.1f} %", fontsize=11)
        plt.tight_layout(); plt.close(fig)
        return fig, _note(kind, n, pad)

    return (explorer,)


@app.cell
def _(IMAGES, mo):
    w_img = mo.ui.dropdown(options=list(IMAGES), value="hrana (pás)", label="obraz")
    w_pad = mo.ui.dropdown(options={"bez paddingu": "none", "nulový": "zero", "zrkadlový": "reflect"},
                           value="zrkadlový", label="padding")
    w_kind = mo.ui.radio(options={"Ideálny": "ideal", "Gaussov": "gauss", "Butterworthov": "butter"},
                         value="Ideálny", label="filter", inline=True)
    w_D0 = mo.ui.slider(start=0.01, stop=0.40, step=0.005, value=0.08, label="D₀ [cykl/px]",
                        show_value=True, debounce=True, full_width=True)
    w_n = mo.ui.slider(start=1, stop=20, step=1, value=2, label="rád n (len Butterworth)",
                       show_value=True, debounce=True, full_width=True)
    mo.vstack([mo.hstack([w_img, w_pad], justify="start"), w_kind, w_D0, w_n])
    return w_D0, w_img, w_kind, w_n, w_pad


@app.cell
def _(explorer, mo, w_D0, w_img, w_kind, w_n, w_pad):
    _fig, _txt = explorer(w_img.value, w_kind.value, w_D0.value, w_n.value, w_pad.value)
    mo.vstack([_fig, mo.md(_txt)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Čo je na tom netriviálne:** zväčšenie $D_0$ (prepustíme viac frekvencií, teda ostrejší obraz) ringing **nezmenší**. Výška zákmitov ostáva ≈ 9 %, vlnky sa len zúžia a posunú bližšie k hrane. Ringing nesúvisí s množstvom odstránených frekvencií, ale s **tvarom prechodu** v $H$: ostrý skok ⇒ oscilujúca PSF. Preto Gaussov filter (hladký prechod, kladná PSF) ringing nemá vôbec a Butterworthov má tým väčší, čím je vyšší rád $n$.

    ## 3.2 Ringing v číslach: Butterworth od $n=1$ po ideálny filter

    Prekmit meriame na 1D skoku (§1.4: rovná hrana sa správa ako 1D filter). Signál má $N=2048$ vzoriek, $D_0=0{,}1$.
    """)


@app.cell
def _(H_butter, H_gauss, H_ideal, fft1, freq, mo, np, plt):
    from scipy.signal import argrelextrema
    Nn = 2048
    sig = np.zeros(Nn)
    sig[Nn // 4:3 * Nn // 4] = 1.0  # pás: hrana hore v i = N/4
    Fs = fft1(sig)
    fa = np.abs(freq(Nn))

    def step_resp(Hv):
        return np.real(fft1(Fs * Hv, inverse=True))
    _D0 = 0.1
    curves = {'ideálny': step_resp(H_ideal(fa, _D0)), 'Gauss': step_resp(H_gauss(fa, _D0))}
    for _n_ in (2, 10):
        curves[f'Butterworth n={_n_}'] = step_resp(H_butter(fa, _D0, _n_))
    ns = np.arange(1, 31)
    over_bw = [step_resp(H_butter(fa, _D0, k)).max() - 1 for k in ns]
    over_id = curves['ideálny'].max() - 1
    _fig, _ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(-30, 41)
    for _k, v in curves.items():
        _ax[0].plot(x, v[Nn // 4 + x], label=_k)
    _ax[0].axhline(1, color='0.7', ls=':')
    _ax[0].axhline(0, color='0.7', ls=':')
    _ax[0].set_title(f'odozva na hranu, D₀ = {_D0}')
    _ax[0].set_xlabel('vzdialenosť od hrany [px]')
    _ax[0].set_ylabel('výstup')
    _ax[0].legend(fontsize=8)
    _ax[1].plot(ns, np.array(over_bw) * 100, 'o-', label='Butterworth')
    _ax[1].axhline(over_id * 100, color='tab:red', ls='--', label='ideálny')
    _ax[1].axhline(0, color='tab:green', ls='--', label='Gauss (0)')
    _ax[1].set_title('prekmit v závislosti od rádu n')
    _ax[1].set_xlabel('rád n')
    _ax[1].set_ylabel('prekmit [% výšky skoku]')
    _ax[1].legend(fontsize=8)
    _D0s = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]
    ov, per = ([], [])
    for _d0 in _D0s:
        _g = step_resp(H_ideal(fa, _d0))
        seg = _g[Nn // 4:Nn // 4 + int(6 / _d0)]
        mx = argrelextrema(seg, np.greater)[0]
        ov.append((_g.max() - 1) * 100)
        per.append(np.diff(mx)[:3].mean())
    _ax[2].plot(_D0s, ov, 'o-')
    _ax[2].set_ylim(0, 12)
    _ax[2].set_title('ideálny LPF: prekmit nezávisí od D₀')
    _ax[2].set_xlabel('D₀ [cyklov/pixel]')
    _ax[2].set_ylabel('prekmit [%]')
    plt.tight_layout()
    mo.output.append(_fig)
    print('Ideálny LPF: D0 | prekmit [%] | nameraná perióda zvlnenia [px] | teória 1/D0 [px]')
    for _d0, o, _p in zip(_D0s, ov, per):
        print(f'             {_d0:4.2f} | {o:9.2f}   | {_p:10.1f}                       | {1 / _d0:6.1f}')
    print('\nButterworth: prekmit [%] pre n = 1, 2, 4, 10, 30:', ', '.join((f'{over_bw[i - 1] * 100:.1f}' for i in (1, 2, 4, 10, 30))))
    print(f"Gauss: prekmit = {(curves['Gauss'].max() - 1) * 100:.1e} % (numerická nula)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Čo si všímať:** prekmit ideálneho filtra je ≈ 9 % pri všetkých $D_0$ a perióda zvlnenia sa s teóriou $1/D_0$ zhoduje. Pri Butterworthovi prekmit rastie z $0$ ($n=1$) monotónne k hodnote ideálneho filtra. Parameter $n$ teda plynule prepína medzi „Gaussovským“ a „ideálnym“ správaním.

    ## 3.3 Fáza vs. amplitúda: plynulý prechod medzi dvoma obrazmi

    Vytvoríme spektrum zmiešané z obrazov $A$ a $B$:

    $$|G|=|F_A|^{\,1-t_a}\,|F_B|^{\,t_a},\qquad e^{j\varphi_G}=\frac{(1-t_p)\,e^{j\varphi_A}+t_p\,e^{j\varphi_B}}{\left|(1-t_p)\,e^{j\varphi_A}+t_p\,e^{j\varphi_B}\right|}$$

    Amplitúdu miešame geometricky (amplitúdy sa pohybujú v rádoch veľkostí), fázu cez normovaný súčet fázorov. Výsledok je reálny, lebo oba obrazy sú reálne (hermitovská symetria zostáva zachovaná).

    **Predpovedz:** čo uvidíš pre $(t_a,t_p)=(1,0)$ a čo pre $(0,1)$? Kde sa obraz „prelomí“, ak necháš $t_a=0$ a pomaly zvyšuješ $t_p$ od 0 do 1?
    """)


@app.cell
def _(IMAGES, fft2, ifft2, np, plt, show01):
    _AS = {}
    def spec_of(name):
        if name not in _AS: _AS[name] = fft2(IMAGES[name])
        return _AS[name]

    def mix(FA, FB, ta, tp):
        amp = np.abs(FA) ** (1 - ta) * np.abs(FB) ** ta
        ph = (1 - tp) * np.exp(1j * np.angle(FA)) + tp * np.exp(1j * np.angle(FB))
        mag = np.abs(ph)
        unit = np.where(mag > 1e-9, ph / np.maximum(mag, 1e-9), np.exp(1j * np.angle(FA)))
        return np.real(ifft2(amp * unit))

    def phase_amp_view(a_name, b_name, ta, tp):
        FA, FB = spec_of(a_name), spec_of(b_name)
        g = mix(FA, FB, ta, tp)
        fig, ax = plt.subplots(1, 4, figsize=(15, 4.1))
        ax[0].imshow(IMAGES[a_name], vmin=0, vmax=1); ax[0].set_title(f"A: {a_name}")
        ax[1].imshow(IMAGES[b_name], vmin=0, vmax=1); ax[1].set_title(f"B: {b_name}")
        ax[2].imshow(show01(g)); ax[2].set_title(f"výsledok  (t_a = {ta:.2f}, t_p = {tp:.2f})")
        Gs = np.log1p(np.abs(np.fft.fftshift(fft2(g))))
        ax[3].imshow(Gs, extent=[-.5, .5, .5, -.5]); ax[3].set_title(r"$\log(1+|F|)$ výsledku")
        ax[3].set_xlabel("$f_x$ [cyklov/pixel]"); ax[3].set_ylabel("$f_y$ [cyklov/pixel]")
        for a in ax[:3]: a.set_xticks([]); a.set_yticks([])
        plt.tight_layout(); plt.close(fig)
        who = lambda t, nm: "A" if t < 0.25 else ("B" if t > 0.75 else "zmes A a B")
        txt = (f"Amplitúda: **{who(ta,'amp')}**, fáza: **{who(tp,'ph')}**. "
               "Výsledok sa vizuálne riadi **fázou**: obsah (kto je na obrázku) určuje fáza, amplitúda dodáva len kontrast a jemnú textúru.")
        return fig, txt

    return (phase_amp_view,)


@app.cell
def _(IMAGES, mo):
    wa = mo.ui.dropdown(options=list(IMAGES), value="camera", label="A")
    wb = mo.ui.dropdown(options=list(IMAGES), value="astronaut", label="B")
    wta = mo.ui.slider(start=0, stop=1, step=0.05, value=1.0, label="t_a (amplitúda)",
                       show_value=True, debounce=True, full_width=True)
    wtp = mo.ui.slider(start=0, stop=1, step=0.05, value=0.0, label="t_p (fáza)",
                       show_value=True, debounce=True, full_width=True)
    mo.vstack([mo.hstack([wa, wb], justify="start"), wta, wtp])
    return wa, wb, wta, wtp


@app.cell
def _(mo, phase_amp_view, wa, wb, wta, wtp):
    _fig, _txt = phase_amp_view(wa.value, wb.value, wta.value, wtp.value)
    mo.vstack([_fig, mo.md(_txt)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Pozorovanie:** pri $(t_a,t_p)=(1,0)$ vidíme $A$, hoci amplitúda je z $B$, a pri $(0,1)$ vidíme $B$. Pri $t_a=0$ a rastúcom $t_p$ sa obraz $B$ „vynára“ z $A$ už pri strednom $t_p$, hoci amplitúda stále patrí $A$. Fázové zarovnanie frekvencií nesie polohy hrán a tvarov, amplitúda len „recept“, aké frekvencie sa v obraze nachádzajú.

    ## 3.4 Bonus: ktorý filter je najlepší na odšumenie?

    Pridáme šum $\mathcal N(0,0{,}08^2)$ a pre každý filter prehľadáme $D_0$. Kvalitu meriame PSNR voči čistému obrazu, $\mathrm{PSNR}=10\log_{10}\!\big(1/\mathrm{MSE}\big)$. Je ringing škodlivý aj v číslach?
    """)


@app.cell
def _(IMAGES, fft2, grid, ifft2, make_H, mo, np, pad_image, plt):
    _rng = np.random.default_rng(3)
    clean = IMAGES['camera']
    noisy = clean + 0.08 * _rng.standard_normal(clean.shape)
    psnr = lambda a, b: 10 * np.log10(1.0 / np.mean((a - b) ** 2))
    _fp, _crop = pad_image(noisy, 'reflect')
    Fn = fft2(_fp)
    Dn = grid(*_fp.shape)
    _D0s = np.linspace(0.03, 0.3, 28)
    cfgs = {'Ideálny': ('ideal', 2), 'Butterworth n=2': ('butter', 2), 'Butterworth n=5': ('butter', 5), 'Gaussov': ('gauss', 2)}
    res, best = ({}, {})
    for lab, (_k, _n_) in cfgs.items():
        ps = []
        for _d0 in _D0s:
            _g = np.real(ifft2(Fn * make_H(_k, Dn, _d0, _n_)))[_crop]
            ps.append(psnr(_g, clean))
        res[lab] = np.array(ps)
        i = int(np.argmax(ps))
        best[lab] = (_D0s[i], ps[i], np.real(ifft2(Fn * make_H(_k, Dn, _D0s[i], _n_)))[_crop])
    _fig, _ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={'width_ratios': [1, 1.4]})
    for lab, ps in res.items():
        _ax[0].plot(_D0s, ps, label=lab)
    _ax[0].axhline(psnr(noisy, clean), color='0.5', ls=':', label='zašumený vstup')
    _ax[0].set_xlabel('D₀ [cyklov/pixel]')
    _ax[0].set_ylabel('PSNR [dB]')
    _ax[0].set_title('kvalita odšumenia vs. D₀')
    _ax[0].legend(fontsize=8)
    strip = np.hstack([np.clip(noisy, 0, 1)[60:200, 60:200]] + [np.clip(best[l][2], 0, 1)[60:200, 60:200] for l in cfgs])
    _ax[1].imshow(strip, vmin=0, vmax=1)
    _ax[1].set_xticks([])
    _ax[1].set_yticks([])
    _ax[1].set_title('výrez: zašumený | ' + ' | '.join(cfgs), fontsize=8)
    plt.tight_layout()
    mo.output.append(_fig)
    print(f"{'filter':18s} {'najlepšie D0':>13s} {'PSNR [dB]':>10s}")
    print(f"{'(zašumený vstup)':18s} {'':>13s} {psnr(noisy, clean):10.2f}")
    for lab, (_d0, _p, _) in best.items():
        print(f'{lab:18s} {_d0:13.3f} {_p:10.2f}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Výsledok:** Gaussov filter dosiahne ≈ 28,1 dB, Butterworth $n=2$ ≈ 28,0 dB, $n=5$ ≈ 27,5 dB a ideálny LPF len ≈ 26,8 dB. Čím ostrejší zrez v $H$, tým horší výsledok. Ideálny filter pritom prepúšťa rovnaké alebo viac frekvencií, ale ringing pridáva do obrazu chybu v podobe nových artefaktov. Pri odšumovaní ide o kompromis medzi potlačením šumu a rozmazaním hrán a mäkký prechod v $H$ ho zvláda lepšie.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Zhrnutie: čo si odniesť

    * Filtrácia vo frekvenčnej oblasti je násobenie $G=H\cdot F$. Ekvivalentom v priestore je konvolúcia s PSF $h=\mathrm{DFT}^{-1}\{H\}$, no **kruhová**, preto padding.
    * **Ringing = oscilujúca PSF = ostrý prechod v $H$.** Ideálny LPF má prekmit ≈ 9 % bez ohľadu na $D_0$, Gaussov 0, Butterworthov rastie s rádom $n$.
    * **Fáza nesie štruktúru** (polohy hrán a tvarov), amplitúda nesie „zloženie frekvencií“. Pri výmene fáz vyhráva obraz, z ktorého je fáza.

    ---
    # 4. Otázky na pochopenie

    Vyber odpoveď, spätná väzba sa zobrazí hneď pod otázkami. Pri nesprávnej odpovedi dostaneš nápovedu, pri správnej vysvetlenie.
    """)


@app.cell
def _(mo):
    QUIZ = [
        dict(q=r"**Q1.** Prečo Gaussov LPF na rozdiel od ideálneho nespôsobuje ringing?",
             options=["Lebo má nižšiu medznú frekvenciu.",
                      "Lebo jeho PSF je všade nezáporná, výstup je vážený priemer vstupu, a preto nemôže prekročiť jeho minimum ani maximum.",
                      "Lebo Gaussov filter nemení fázu.",
                      "Lebo prepúšťa viac frekvencií než ideálny."],
             correct=1, why=r"Gaussov $H$ ↔ Gaussova PSF; kladné váhy ⇒ žiadne záporné laloky ⇒ žiadny prekmit.",
             hint="Pozri graf PSF v §3.1 (červené časti) a čo hovorí o jeho znamienku."),
        dict(q=r"**Q2.** Na hrane použijeme ideálny LPF s $D_0=0{,}05$ a potom s $D_0=0{,}10$. Čo sa zmení na ringingu?",
             options=["Prekmit sa zmenší na polovicu, perióda ostane.",
                      "Ringing zmizne, lebo prepustíme viac frekvencií.",
                      "Prekmit ostane ≈ 9 %, perióda zvlnenia sa zmenší z ≈ 20 px na ≈ 10 px.",
                      "Prekmit sa zdvojnásobí, perióda ostane."],
             correct=2, why=r"Odozva na skok je $\tfrac12+\tfrac1\pi\mathrm{Si}(2\pi D_0x)$: výška prekmitu sa nemení, súradnica sa škáluje s $D_0$, perióda ≈ $1/D_0$.",
             hint="Pozri tretí graf a tabuľku v §3.2."),
        dict(q=r"**Q3.** Pri akom ráde $n$ Butterworthov LPF nemá v odozve na hranu žiadny prekmit?",
             options=["n = 2", "n = 1", "n = 5", "pre žiadne n"],
             correct=1, why=r"Pre $n=1$ je odozva na hranu monotónna (PSF je nezáporná). Od $n=2$ je prekmit nenulový a s $n$ rastie k hodnote ideálneho filtra (≈ 9 %).",
             hint="Pozri ľavý a stredný graf v §3.2 a posuvník n v §3.1."),
        dict(q=r"**Q4.** Zloženie $G=|F_A|\,e^{j\varphi_B}$ po spätnej transformácii vyzerá ako…",
             options=["A, lebo amplitúda určuje obsah obrazu.",
                      "B, lebo fáza nesie polohy hrán a tvarov; amplitúda A dodá len celkový frekvenčný charakter.",
                      "Priemer A a B.",
                      "Šum bez štruktúry."],
             correct=1, why="Oppenheim & Lim (1981): pri rekonštrukcii obrazu je fáza zásadnejšia než amplitúda.",
             hint="Vyskúšaj (t_a, t_p) = (0, 1) v §3.3."),
        dict(q=r"**Q5.** Prečo pred filtráciou pridávame padding?",
             options=["Aby bola FFT rýchlejšia.",
                      "Aby sme zvýšili rozlíšenie obrazu.",
                      r"Súčin H·F zodpovedá kruhovej konvolúcii, bez paddingu by sa obsah pri jednom okraji prejavil aj pri opačnom.",
                      "Aby Gaussov filter fungoval."],
             correct=2, why="DFT predpokladá periodický obraz. Padding (najlepšie zrkadlový) túto periodicitu odstráni z dosahu filtra.",
             hint="Prepni padding na „bez paddingu“ pri obraze `camera` v §3.1 a pozri okraje."),
        dict(q=r"**Q6.** Gaussov LPF s $D_0=0{,}05$ cykl/px zodpovedá priestorovému Gaussovmu rozmazaniu s $\sigma\approx$…",
             options=["0,3 px", "3,2 px", "20 px", "1,6 px"],
             correct=1, why=r"$\sigma=1/(2\pi D_0)=1/(2\pi\cdot0{,}05)\approx3{,}18$ px. Vyššia medzná frekvencia ⇒ menšie rozmazanie.",
             hint="Vzorec je v §1.3 a bol overený voči `scipy.ndimage.fourier_gaussian` v §2.4."),
        dict(q=r"**Q7.** Z obrazu zachováme buď iba amplitúdu (fáza = 0), alebo iba fázu (amplitúda = 1). V ktorom prípade sa dá rozpoznať scéna?",
             options=["V oboch rovnako.", "Len pri zachovanej amplitúde.",
                      "Pri zachovanej fáze sa zachovajú hrany a kontúry, amplitúda bez fázy dá nečitateľnú škvrnu.", "V žiadnom."],
             correct=2, why="Fáza nesie polohy (veta o posune), preto „len fáza“ stále ukazuje kontúry.",
             hint="Pozri §2.5, horný riadok."),
    ]
    def feedback(qz, v):
        if v is None:
            return mo.md("")
        if v == qz["correct"]:
            return mo.callout(mo.md("✅ **Správne.** " + qz["why"]), kind="success")
        return mo.callout(mo.md("❌ **Zatiaľ nie.** Nápoveda: " + qz["hint"]), kind="danger")

    return QUIZ, feedback


@app.cell
def _(QUIZ, mo):
    r1 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[0]["options"])})
    return (r1,)


@app.cell
def _(QUIZ, feedback, mo, r1):
    mo.vstack([mo.md(QUIZ[0]["q"]), r1, feedback(QUIZ[0], r1.value)])


@app.cell
def _(QUIZ, mo):
    r2 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[1]["options"])})
    return (r2,)


@app.cell
def _(QUIZ, feedback, mo, r2):
    mo.vstack([mo.md(QUIZ[1]["q"]), r2, feedback(QUIZ[1], r2.value)])


@app.cell
def _(QUIZ, mo):
    r3 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[2]["options"])})
    return (r3,)


@app.cell
def _(QUIZ, feedback, mo, r3):
    mo.vstack([mo.md(QUIZ[2]["q"]), r3, feedback(QUIZ[2], r3.value)])


@app.cell
def _(QUIZ, mo):
    r4 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[3]["options"])})
    return (r4,)


@app.cell
def _(QUIZ, feedback, mo, r4):
    mo.vstack([mo.md(QUIZ[3]["q"]), r4, feedback(QUIZ[3], r4.value)])


@app.cell
def _(QUIZ, mo):
    r5 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[4]["options"])})
    return (r5,)


@app.cell
def _(QUIZ, feedback, mo, r5):
    mo.vstack([mo.md(QUIZ[4]["q"]), r5, feedback(QUIZ[4], r5.value)])


@app.cell
def _(QUIZ, mo):
    r6 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[5]["options"])})
    return (r6,)


@app.cell
def _(QUIZ, feedback, mo, r6):
    mo.vstack([mo.md(QUIZ[5]["q"]), r6, feedback(QUIZ[5], r6.value)])


@app.cell
def _(QUIZ, mo):
    r7 = mo.ui.radio(options={t: k for k, t in enumerate(QUIZ[6]["options"])})
    return (r7,)


@app.cell
def _(QUIZ, feedback, mo, r7):
    mo.vstack([mo.md(QUIZ[6]["q"]), r7, feedback(QUIZ[6], r7.value)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    # 5. Zdroje a citácie

    1. R. C. Gonzalez, R. E. Woods: *Digital Image Processing*, 4th ed., Pearson, 2018. Kap. 4 (filtrácia vo frekvenčnej oblasti: ideálny, Butterworthov a Gaussov LPF, ringing, padding).
    2. A. V. Oppenheim, J. S. Lim: *The importance of phase in signals*, Proceedings of the IEEE 69(5), 529–541, 1981.
    3. J. W. Cooley, J. W. Tukey: *An algorithm for the machine calculation of complex Fourier series*, Mathematics of Computation 19(90), 297–301, 1965.
    4. S. Butterworth: *On the theory of filter amplifiers*, Experimental Wireless and the Wireless Engineer 7, 536–541, 1930.
    5. J. W. Gibbs: *Fourier's series*, Nature 59, 1899. Pôvodný popis Gibbsovho javu.
    6. A. V. Oppenheim, R. W. Schafer: *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010. DFT, veta o posune, kruhová konvolúcia.
    7. S. van der Walt et al.: *scikit-image: image processing in Python*, PeerJ 2:e453, 2014. Referencia pre `skimage.filters.butterworth`; testovacie obrazy `data.camera()` a `data.astronaut()`.
    8. P. Virtanen et al.: *SciPy 1.0: fundamental algorithms for scientific computing in Python*, Nature Methods 17, 261–272, 2020. Referencia pre `scipy.ndimage.fourier_gaussian`, `gaussian_filter`.
    9. C. R. Harris et al.: *Array programming with NumPy*, Nature 585, 357–362, 2020. Referencia pre `numpy.fft`.
    10. J. D. Hunter: *Matplotlib: a 2D graphics environment*, Computing in Science & Engineering 9(3), 90–95, 2007.

    Testovacie obrazy: `camera` (cameraman, MIT) a `astronaut` (E. Collins, NASA, public domain) pochádzajú z balíka scikit-image.


    **Orientácia v kóde**

    | funkcia | čo robí | sekcia |
    |---|---|---|
    | `fft1`, `fft2`, `ifft2` | vlastná radix-2 FFT (bit-reversal + motýliky, separabilita) | 2.1 |
    | `freq`, `grid` | frekvencie v cykloch/pixel a radiálna vzdialenosť $D(u,v)$ | 2.1 |
    | `H_ideal`, `H_gauss`, `H_butter`, `make_H` | prenosové funkcie | 2.2 |
    | `pad_image`, `lowpass` | padding a celý filtračný reťazec | 2.2 |
    | `explorer`, `get_spec` | prieskumník filtrov (spektrum sa cachuje, mení sa len $H$) | 3.1 |
    | `mix`, `phase_amp_view` | miešanie amplitúdy a fázy dvoch obrazov | 3.3 |
    | `QUIZ`, `mo.ui.array` | otázky s okamžitou spätnou väzbou | 4 |
    """)


if __name__ == "__main__":
    app.run()
