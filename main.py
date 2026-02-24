
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import math
import pandas as pd


VARIANT = 1 


# ============================================
# === ПАРАМЕТРЫ ДЛЯ ВСЕХ 35 ВАРИАНТОВ ===
# ============================================
params = {
    # Вариант 1
    1: {
        'Fd': 2300,      # частота дискретизации (Гц)
        'T_sign': 6,      # длительность сигнала (сек)
        'F_ECG': 64,      # частота сердечных сокращений (уд/мин)
        'A_WB': 90 / 1000,   # амплитуда белого шума (переводим мВ -> В)
        'A_sin1': 120 / 1000, # амплитуда сетевой наводки (мВ -> В)
        'F_sin2': 0.2      # частота низкочастотной помехи (Гц)
    },
    
    # Вариант 2
    2: {
        'Fd': 410,
        'T_sign': 9,
        'F_ECG': 77,
        'A_WB': 86 / 1000,
        'A_sin1': 90 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 3
    3: {
        'Fd': 990,
        'T_sign': 9,
        'F_ECG': 58,
        'A_WB': 86 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 4
    4: {
        'Fd': 630,
        'T_sign': 4,
        'F_ECG': 54,
        'A_WB': 86 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 5
    5: {
        'Fd': 600,
        'T_sign': 9,
        'F_ECG': 53,
        'A_WB': 98 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 6
    6: {
        'Fd': 340,
        'T_sign': 4,
        'F_ECG': 64,
        'A_WB': 110 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 7
    7: {
        'Fd': 300,
        'T_sign': 6,
        'F_ECG': 72,
        'A_WB': 94 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 8
    8: {
        'Fd': 880,
        'T_sign': 4,
        'F_ECG': 53,
        'A_WB': 70 / 1000,
        'A_sin1': 114 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 9
    9: {
        'Fd': 2300,
        'T_sign': 6,
        'F_ECG': 62,
        'A_WB': 70 / 1000,
        'A_sin1': 114 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 10
    10: {
        'Fd': 940,
        'T_sign': 5,
        'F_ECG': 68,
        'A_WB': 82 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 11
    11: {
        'Fd': 830,
        'T_sign': 10,
        'F_ECG': 62,
        'A_WB': 74 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 12
    12: {
        'Fd': 760,
        'T_sign': 5,
        'F_ECG': 56,
        'A_WB': 98 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 13
    13: {
        'Fd': 400,
        'T_sign': 7,
        'F_ECG': 66,
        'A_WB': 90 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 14
    14: {
        'Fd': 1200,
        'T_sign': 5,
        'F_ECG': 66,
        'A_WB': 86 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 15
    15: {
        'Fd': 660,
        'T_sign': 8,
        'F_ECG': 59,
        'A_WB': 82 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 16
    16: {
        'Fd': 880,
        'T_sign': 7,
        'F_ECG': 52,
        'A_WB': 90 / 1000,
        'A_sin1': 114 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 17
    17: {
        'Fd': 390,
        'T_sign': 5,
        'F_ECG': 88,
        'A_WB': 86 / 1000,
        'A_sin1': 84 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 18
    18: {
        'Fd': 2000,
        'T_sign': 10,
        'F_ECG': 52,
        'A_WB': 86 / 1000,
        'A_sin1': 96 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 19
    19: {
        'Fd': 500,
        'T_sign': 5,
        'F_ECG': 62,
        'A_WB': 86 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 20
    20: {
        'Fd': 340,
        'T_sign': 9,
        'F_ECG': 64,
        'A_WB': 94 / 1000,
        'A_sin1': 60 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 21
    21: {
        'Fd': 1300,
        'T_sign': 8,
        'F_ECG': 64,
        'A_WB': 98 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 22
    22: {
        'Fd': 340,
        'T_sign': 7,
        'F_ECG': 62,
        'A_WB': 98 / 1000,
        'A_sin1': 96 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 23
    23: {
        'Fd': 2200,
        'T_sign': 10,
        'F_ECG': 53,
        'A_WB': 94 / 1000,
        'A_sin1': 108 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 24
    24: {
        'Fd': 910,
        'T_sign': 9,
        'F_ECG': 64,
        'A_WB': 90 / 1000,
        'A_sin1': 96 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 25
    25: {
        'Fd': 750,
        'T_sign': 10,
        'F_ECG': 58,
        'A_WB': 102 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 26
    26: {
        'Fd': 1500,
        'T_sign': 9,
        'F_ECG': 62,
        'A_WB': 70 / 1000,
        'A_sin1': 108 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 27
    27: {
        'Fd': 390,
        'T_sign': 8,
        'F_ECG': 72,
        'A_WB': 90 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 28
    28: {
        'Fd': 400,
        'T_sign': 9,
        'F_ECG': 52,
        'A_WB': 74 / 1000,
        'A_sin1': 120 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 29
    29: {
        'Fd': 680,
        'T_sign': 6,
        'F_ECG': 52,
        'A_WB': 98 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 30
    30: {
        'Fd': 2900,
        'T_sign': 4,
        'F_ECG': 68,
        'A_WB': 94 / 1000,
        'A_sin1': 102 / 1000,
        'F_sin2': 0.4
    },
    
    # Вариант 31
    31: {
        'Fd': 540,
        'T_sign': 9,
        'F_ECG': 58,
        'A_WB': 70 / 1000,
        'A_sin1': 72 / 1000,
        'F_sin2': 0.2
    },
    
    # Вариант 32
    32: {
        'Fd': 840,
        'T_sign': 10,
        'F_ECG': 70,
        'A_WB': 94 / 1000,
        'A_sin1': 90 / 1000,
        'F_sin2': 0.25
    },
    
    # Вариант 33
    33: {
        'Fd': 2100,
        'T_sign': 9,
        'F_ECG': 63,
        'A_WB': 94 / 1000,
        'A_sin1': 66 / 1000,
        'F_sin2': 0.3
    },
    
    # Вариант 34
    34: {
        'Fd': 500,
        'T_sign': 10,
        'F_ECG': 64,
        'A_WB': 82 / 1000,
        'A_sin1': 108 / 1000,
        'F_sin2': 0.35
    },
    
    # Вариант 35
    35: {
        'Fd': 450,
        'T_sign': 8,
        'F_ECG': 56,
        'A_WB': 74 / 1000,
        'A_sin1': 108 / 1000,
        'F_sin2': 0.4
    }
}


p = params[VARIANT]
Fd = p['Fd']                
T_sign = p['T_sign']         
F_ECG = p['F_ECG']           
A_WB = p['A_WB'] / 1000      
A_sin1 = p['A_sin1'] / 1000  
F_sin2 = p['F_sin2']        
A_sin2 = 2 * A_sin1          



def p_wav(x, a, d, t, li):
    """P-зубец"""
    l = li
    x = x + t
    b = (2 * l) / d
    n = 100
    p1 = 1 / l
    p2 = 0
    for i in range(1, n + 1):
        harm = (((np.sin((np.pi / (2 * b)) * (b - 2 * i))) / (b - 2 * i)
                + (np.sin((np.pi / (2 * b)) * (b + 2 * i))) / (b + 2 * i))
                * (2 / np.pi)) * np.cos((i * np.pi * x) / l)
        p2 += harm
    return a * (p1 + p2)

def q_wav(x, a, d, t, li):
    """Q-зубец"""
    l = li
    x = x + t
    b = (2 * l) / d
    n = 100
    q1 = (a / (2 * b)) * (2 - b)
    q2 = 0
    for i in range(1, n + 1):
        harm = ((2 * b * a) / (i * i * np.pi**2)) * (1 - np.cos((i * np.pi) / b)) \
               * np.cos((i * np.pi * x) / l)
        q2 += harm
    return -1 * (q1 + q2)

def qrs_wav(x, a, d, li):
    """QRS-комплекс"""
    l = li
    b = (2 * l) / d
    n = 100
    qrs1 = (a / (2 * b)) * (2 - b)
    qrs2 = 0
    for i in range(1, n + 1):
        harm = ((2 * b * a) / (i * i * np.pi**2)) * (1 - np.cos((i * np.pi) / b)) \
               * np.cos((i * np.pi * x) / l)
        qrs2 += harm
    return qrs1 + qrs2

def s_wav(x, a, d, t, li):
    """S-зубец"""
    l = li
    x = x - t
    b = (2 * l) / d
    n = 100
    s1 = (a / (2 * b)) * (2 - b)
    s2 = 0
    for i in range(1, n + 1):
        harm = ((2 * b * a) / (i * i * np.pi**2)) * (1 - np.cos((i * np.pi) / b)) \
               * np.cos((i * np.pi * x) / l)
        s2 += harm
    return -1 * (s1 + s2)

def t_wav(x, a, d, t, li):
    """T-зубец"""
    l = li
    x = x - t - 0.045
    b = (2 * l) / d
    n = 100
    t1 = 1 / l
    t2 = 0
    for i in range(1, n + 1):
        harm = (((np.sin((np.pi / (2 * b)) * (b - 2 * i))) / (b - 2 * i)
                + (np.sin((np.pi / (2 * b)) * (b + 2 * i))) / (b + 2 * i))
                * (2 / np.pi)) * np.cos((i * np.pi * x) / l)
        t2 += harm
    return a * (t1 + t2)

def u_wav(x, a, d, t, li):
    """U-зубец"""
    l = li
    x = x - t
    b = (2 * l) / d
    n = 100
    u1 = 1 / l
    u2 = 0
    for i in range(1, n + 1):
        harm = (((np.sin((np.pi / (2 * b)) * (b - 2 * i))) / (b - 2 * i)
                + (np.sin((np.pi / (2 * b)) * (b + 2 * i))) / (b + 2 * i))
                * (2 / np.pi)) * np.cos((i * np.pi * x) / l)
        u2 += harm
    return a * (u1 + u2)

def def_one_ECG_cycle(n):
    """Генерация одного кардиоцикла длиной n точек"""
    x = np.arange(0, n) / n
    li = 30 / 60  
    
   
    a_pwav, d_pwav, t_pwav = 0.25, 0.09, 0.16
    a_qwav, d_qwav, t_qwav = 0.025, 0.066, 0.166
    a_qrswav, d_qrswav = 1.6, 0.11
    a_swav, d_swav, t_swav = 0.25, 0.066, 0.09
    a_twav, d_twav, t_twav = 0.35, 0.142, 0.2
    a_uwav, d_uwav, t_uwav = 0.035, 0.0476, 0.433
    
    pwav = p_wav(x, a_pwav, d_pwav, t_pwav, li)
    qwav = q_wav(x, a_qwav, d_qwav, t_qwav, li)
    qrswav = qrs_wav(x, a_qrswav, d_qrswav, li)
    swav = s_wav(x, a_swav, d_swav, t_swav, li)
    twav = t_wav(x, a_twav, d_twav, t_twav, li)
    uwav = u_wav(x, a_uwav, d_uwav, t_uwav, li)
    
    sig = pwav + qwav + qrswav + swav + twav + uwav
  
    shift = int(round(n / 2))
    sig = np.concatenate((sig[shift:], sig[:shift]))
    sig = sig - np.mean(sig)
    return sig



def white_noise(A, N):
    """
    A - амплитуда шума
    N - количество точек
    """
    noise = np.random.rand(N)  
    noise = 2 * noise - 1       
    return A * noise



def harmonic_noise(A, Fd, F_sin, N):
    """
    A - амплитуда
    Fd - частота дискретизации (Гц)
    F_sin - частота синуса (Гц)
    N - количество точек
    """
    td = 1 / Fd
    t = np.arange(0, N * td, td)
    if len(t) < N:
        t = np.append(t, t[-1] + td)
    t = t[:N]
    return A * np.sin(2 * np.pi * F_sin * t)



def ecg_signal(Fd, F_ECG, T_sign, A_ECG=1.0):
    """
    Генерация ЭКГ длительностью T_sign секунд
    A_ECG - амплитудный множитель (по умолчанию 1)
    """
    T_ECG = 60 / F_ECG                
    n_cycle = int(round(T_ECG * Fd))  
    N_ECG = int(np.ceil(T_sign / T_ECG))  
    
    one_cycle = def_one_ECG_cycle(n_cycle)
    ecg = np.tile(one_cycle, N_ECG)
    
   
    N_total = int(T_sign * Fd)
    ecg = ecg[:N_total]
    
    
    ecg = ecg / np.max(np.abs(ecg)) * A_ECG
    return ecg


def real_ecg_signal(T_sign, filename="ecg.xlsx"):
    """
    Загрузка реальной ЭКГ из Excel-файла
    Частота дискретизации в файле - 500 Гц
    """
    try:
        df = pd.read_excel(filename)
        
        t = df.iloc[:, 0].values
        ecg = df.iloc[:, 1].values
        
       
        Fd_file = 500
        N_required = int(T_sign * Fd_file)
        
        if len(ecg) >= N_required:
            ecg = ecg[:N_required]
        else:
        
            repeats = int(np.ceil(N_required / len(ecg)))
            ecg = np.tile(ecg, repeats)[:N_required]
        
        # Нормируем
        ecg = ecg / np.max(np.abs(ecg))
        return ecg
    except FileNotFoundError:
        print(f"Файл {filename} не найден. Пропускаем реальную ЭКГ.")
        return None



def noisy_ecg(Fd, T_sign, F_ECG, A_ECG, A_wn, A_sin1, A_sin2, F_sin2):
    """
    Суммирование ЭКГ, белого шума и двух гармонических помех
    """
    N_total = int(T_sign * Fd)
    
    
    ecg_clean = ecg_signal(Fd, F_ECG, T_sign, A_ECG)
    wn = white_noise(A_wn, N_total)
    harm1 = harmonic_noise(A_sin1, Fd, 50, N_total) 
    harm2 = harmonic_noise(A_sin2, Fd, F_sin2, N_total)
    
    # Сумма
    noisy = ecg_clean + wn + harm1 + harm2
    return noisy, ecg_clean, wn, harm1, harm2



def convolve_custom(sign, h):
    """
    Собственная реализация свёртки
    sign - входной сигнал
    h - импульсная характеристика (ядро фильтра)
    """
    L_h = len(h)
    L_s = len(sign)
    
    
    sign_padded = np.concatenate([np.zeros(L_h - 1), sign, np.zeros(L_h - 1)])
    
 
    h_inv = h[::-1]
    
   
    out = np.zeros(L_h + L_s - 1)
    
    
    for i in range(L_h + L_s - 1):
        data = sign_padded[i:i + L_h]
        out[i] = np.sum(data * h_inv)
    
    return out


def moving_average_filter(M):
    """Усредняющий фильтр длины M"""
    return np.ones(M) / M

def sinc_filter(Fd, f_ecg):
    """Оконный Sinc-фильтр (ФНЧ)"""
    m = 100  
    k = 0.49
    fc = f_ecg / Fd / 5 
    h = np.ones(m)
    center = m / 2
    
    for i in range(m):
        if i == center:
            h[i] = h[i] * (2 * math.pi * fc * k)
        else:
            h[i] = h[i] * (k * (math.sin(2 * math.pi * fc * (i - center)) / (i - center)))
      
        h[i] = h[i] * (0.54 - 0.46 * math.cos(2 * math.pi * i / m))
    return h

def elliptic_filter(N=3, Rp=0.9, Rs=100, NCF=0.1):
    """Эллиптический фильтр (импульсная характеристика)"""
    b, a = signal.ellip(N, Rp, Rs, NCF)
    impulse = np.zeros(100)
    impulse[0] = 1.0
    h = signal.lfilter(b, a, impulse)
    return h

def butterworth_filter(FO=4, NCF=0.1):
    """Фильтр Баттерворта (импульсная характеристика)"""
    b, a = signal.butter(FO, NCF)
    impulse = np.zeros(100)
    impulse[0] = 1.0
    h = signal.lfilter(b, a, impulse)
    return h



def main():
    print(f"Лабораторная работа №1. Вариант {VARIANT}")
    print(f"Параметры: Fd={Fd} Гц, T_sign={T_sign} с, F_ECG={F_ECG} уд/мин")
    
    # === Пункт 4.2: Один кардиоцикл ===
    print("\n4.2. Генерация одного кардиоцикла (1000 точек)...")
    ecg_one = def_one_ECG_cycle(1000)
    plt.figure(figsize=(10, 4))
    plt.plot(ecg_one)
    plt.title('Один кардиоцикл (1000 точек)')
    plt.xlabel('Отсчеты')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    plt.show()
    
    # === Пункт 4.3: Белый шум ===
    print("\n4.3. Генерация белого шума...")
    N_wn = 500  # для наглядности берем немного точек
    wn_demo = white_noise(A_WB, N_wn)
    plt.figure(figsize=(10, 4))
    plt.plot(wn_demo)
    plt.title(f'Белый шум (амплитуда {A_WB*1000:.1f} мВ, {N_wn} точек)')
    plt.xlabel('Отсчеты')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    plt.show()
    
    # === Пункт 4.4: Гармонический шум ===
    print("\n4.4. Генерация гармонического шума (сетевая наводка 50 Гц)...")
    N_sin = 500
    harm_demo = harmonic_noise(A_sin1, Fd, 50, N_sin)
    plt.figure(figsize=(10, 4))
    plt.plot(harm_demo)
    plt.title(f'Гармонический шум 50 Гц (амплитуда {A_sin1*1000:.1f} мВ)')
    plt.xlabel('Отсчеты')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    plt.show()
    
    # === Пункт 4.5-4.7: Зашумленный ЭКГ-сигнал ===
    print("\n4.5-4.7. Формирование зашумленного ЭКГ-сигнала...")
    A_ECG = 1.0  # амплитуда чистой ЭКГ (нормируем к 1)
    noisy, clean, wn, harm1, harm2 = noisy_ecg(
        Fd, T_sign, F_ECG, A_ECG, A_WB, A_sin1, A_sin2, F_sin2
    )
    
    
    t = np.arange(len(noisy)) / Fd
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(5, 1, 1)
    plt.plot(t, clean)
    plt.title('Чистый ЭКГ-сигнал')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 2)
    plt.plot(t, wn)
    plt.title('Белый шум')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 3)
    plt.plot(t, harm1)
    plt.title('Сетевая наводка (50 Гц)')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 4)
    plt.plot(t, harm2)
    plt.title(f'Низкочастотная помеха ({F_sin2} Гц)')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 5)
    plt.plot(t, noisy)
    plt.title('Зашумленный ЭКГ-сигнал (сумма)')
    plt.xlabel('Время (с)')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # === Пункт 4.8: Свёртка с различными фильтрами ===
    print("\n4.8. Применение свёртки с разными фильтрами...")
    
    # Получаем импульсные характеристики фильтров
    h_ma = moving_average_filter(M=15)
    h_sinc = sinc_filter(Fd, F_ECG)
    h_ellip = elliptic_filter(N=3, Rp=0.9, Rs=100, NCF=0.1)
    h_butter = butterworth_filter(FO=4, NCF=0.1)
    
    
    filtered_ma = np.convolve(noisy, h_ma, mode='same')
    filtered_sinc = np.convolve(noisy, h_sinc, mode='same')
    filtered_ellip = np.convolve(noisy, h_ellip, mode='same')
    filtered_butter = np.convolve(noisy, h_butter, mode='same')
    
    
    custom_conv = convolve_custom(noisy[:100], h_ma[:20]) 
    
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(5, 1, 1)
    plt.plot(t, noisy)
    plt.title('Исходный зашумленный сигнал')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 2)
    plt.plot(t, filtered_ma)
    plt.title('После усредняющего фильтра (M=15)')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 3)
    plt.plot(t, filtered_sinc[:len(t)])
    plt.title('После sinc-фильтра')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 4)
    plt.plot(t, filtered_ellip[:len(t)])
    plt.title('После эллиптического фильтра')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.subplot(5, 1, 5)
    plt.plot(t, filtered_butter[:len(t)])
    plt.title('После фильтра Баттерворта')
    plt.xlabel('Время (с)')
    plt.ylabel('Амплитуда')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # === Пункт 4.6: Реальная ЭКГ (если есть файл) ===
    print("\n4.6. Попытка загрузки реальной ЭКГ из файла ecg.xlsx...")
    real_ecg = real_ecg_signal(T_sign)
    if real_ecg is not None:
        t_real = np.arange(len(real_ecg)) / 500  # 500 Гц
        plt.figure(figsize=(10, 4))
        plt.plot(t_real, real_ecg)
        plt.title('Реальная ЭКГ (из файла)')
        plt.xlabel('Время (с)')
        plt.ylabel('Амплитуда')
        plt.grid(True)
        plt.show()
    
    print("\nЛабораторная работа выполнена!")

if __name__ == "__main__":
    main()