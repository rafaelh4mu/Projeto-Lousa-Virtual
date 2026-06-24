import cv2
import numpy as np
import mediapipe as mp
import time
import os

# ---------------------------------------------------------------------------
# CONFIGURAÇÕES GERAIS
# ---------------------------------------------------------------------------
LARGURA, ALTURA = 1280, 720
ESPESSURA_PINCEL = 8
ESPESSURA_BORRACHA = 40

# AJUSTE: Caminho relativo para funcionar perfeitamente no Windows/VS Code
PASTA_SAIDA = "outputs"

# Paleta de cores (BGR, pois o OpenCV usa essa ordem) -----------------------
CORES = {
    "Vermelho": (0, 0, 255),
    "Verde":    (0, 200, 0),
    "Azul":     (255, 0, 0),
    "Amarelo":  (0, 220, 220),
    "Branco":   (255, 255, 255),
}

# ---------------------------------------------------------------------------
# MEDIAPIPE HANDS - inicialização do detector de mãos
# ---------------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

detector_maos = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# IDs dos landmarks da ponta de cada dedo no modelo do MediaPipe
PONTAS_DEDOS = [4, 8, 12, 16, 20]   # polegar, indicador, médio, anelar, mínimo
JUNTAS_DEDOS = [3, 6, 10, 14, 18]   # junta imediatamente abaixo de cada ponta


def dedos_levantados(landmarks, largura_img):
    """
    Recebe os 21 landmarks da mão e devolve uma lista de 5 booleanos,
    indicando quais dedos estão esticados (True) ou dobrados (False).
    Ordem: [polegar, indicador, médio, anelar, mínimo]
    """
    pontos = landmarks
    dedos = []

    # Polegar: comparação no eixo X (varia se a mão é destra/canhota na imagem espelhada)
    if pontos[4].x < pontos[3].x:
        dedos.append(pontos[4].x < pontos[17].x)
    else:
        dedos.append(pontos[4].x > pontos[17].x)

    # Demais dedos: ponta acima da junta (eixo Y, lembrando que Y cresce p/ baixo)
    for ponta, junta in zip(PONTAS_DEDOS[1:], JUNTAS_DEDOS[1:]):
        dedos.append(pontos[ponta].y < pontos[junta].y)

    return dedos


def identificar_gesto(dedos):
    """Traduz o padrão de dedos levantados para um 'modo' de operação."""
    total = sum(dedos)
    indicador = dedos[1]
    medio = dedos[2]

    if total >= 4:
        return "PAUSA"
    if indicador and medio and total == 2:
        return "SELECAO"
    if indicador and not medio and total == 1:
        return "DESENHO"
    if total == 0:
        return "BORRACHA"
    return "PAUSA"


def desenhar_barra_ferramentas(frame, cor_atual):
    """Desenha a barra superior com paleta de cores e botões de ação."""
    cv2.rectangle(frame, (0, 0), (LARGURA, 80), (40, 40, 40), -1)

    x = 20
    zonas_cor = {}
    for nome, cor in CORES.items():
        cv2.rectangle(frame, (x, 10), (x + 60, 70), cor, -1)
        borda = (255, 255, 255) if cor == cor_atual else (0, 0, 0)
        cv2.rectangle(frame, (x, 10), (x + 60, 70), borda, 3)
        zonas_cor[nome] = (x, 10, x + 60, 70)
        x += 80

    # Botão BORRACHA
    cv2.rectangle(frame, (x, 10), (x + 140, 70), (90, 90, 90), -1)
    cv2.putText(frame, "BORRACHA", (x + 10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    zona_borracha = (x, 10, x + 140, 70)
    x += 160

    # Botão LIMPAR
    cv2.rectangle(frame, (x, 10), (x + 120, 70), (60, 60, 160), -1)
    cv2.putText(frame, "LIMPAR", (x + 15, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    zona_limpar = (x, 10, x + 120, 70)
    x += 140

    # Botão SALVAR
    cv2.rectangle(frame, (x, 10), (x + 120, 70), (60, 160, 60), -1)
    cv2.putText(frame, "SALVAR", (x + 12, 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    zona_salvar = (x, 10, x + 120, 70)

    return zonas_cor, zona_borracha, zona_limpar, zona_salvar


def ponto_na_zona(px, py, zona):
    x1, y1, x2, y2 = zona
    return x1 <= px <= x2 and y1 <= py <= y2


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)

    captura = cv2.VideoCapture(0)
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA)

    if not captura.isOpened():
        print("Erro: não foi possível acessar a webcam. Verifique suas permissões.")
        return

    # Canvas (lousa) virtual: começa em branco (preto = sem traço)
    canvas = np.zeros((ALTURA, LARGURA, 3), dtype=np.uint8)

    cor_atual = CORES["Vermelho"]
    modo_atual = "PAUSA"
    ponto_anterior = None

    # Para cálculo de FPS (métrica de desempenho do sistema, citada nos testes)
    tempo_anterior = time.time()
    fps = 0

    print("Lousa Virtual iniciada. Pressione 'q' para sair, 's' para salvar, 'c' para limpar.")

    while True:
        ok, frame = captura.read()
        if not ok:
            print("Falha ao capturar frame da câmera.")
            break

        frame = cv2.flip(frame, 1)  # espelha p/ comportamento tipo "espelho"
        frame = cv2.resize(frame, (LARGURA, ALTURA))

        resultado = detector_maos.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        zonas_cor, zona_borracha, zona_limpar, zona_salvar = desenhar_barra_ferramentas(
            frame, cor_atual
        )

        if resultado.multi_hand_landmarks:
            landmarks = resultado.multi_hand_landmarks[0].landmark

            mp_draw.draw_landmarks(
                frame, resultado.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS
            )

            dedos = dedos_levantados(landmarks, LARGURA)
            modo_atual = identificar_gesto(dedos)

            # Ponta do dedo indicador = "caneta"
            ponta_indicador = landmarks[8]
            px, py = int(ponta_indicador.x * LARGURA), int(ponta_indicador.y * ALTURA)

            if modo_atual == "SELECAO" and py < 80:
                # Verifica clique nos botões da barra
                for nome, zona in zonas_cor.items():
                    if ponto_na_zona(px, py, zona):
                        cor_atual = CORES[nome]
                if ponto_na_zona(px, py, zona_borracha):
                    modo_atual = "BORRACHA_FORCADA"
                if ponto_na_zona(px, py, zona_limpar):
                    canvas[:] = 0
                if ponto_na_zona(px, py, zona_salvar):
                    caminho = os.path.join(PASTA_SAIDA, "lousa_salva.png")
                    cv2.imwrite(caminho, canvas)
                    print(f"Lousa salva em: {caminho}")
                ponto_anterior = None

            elif modo_atual == "DESENHO":
                if ponto_anterior is not None:
                    cv2.line(canvas, ponto_anterior, (px, py), cor_atual, ESPESSURA_PINCEL)
                ponto_anterior = (px, py)
                cv2.circle(frame, (px, py), 10, cor_atual, -1)

            elif modo_atual == "BORRACHA":
                if ponto_anterior is not None:
                    cv2.line(canvas, ponto_anterior, (px, py), (0, 0, 0), ESPESSURA_BORRACHA)
                ponto_anterior = (px, py)
                cv2.circle(frame, (px, py), ESPESSURA_BORRACHA // 2, (50, 50, 50), 2)

            else:  # PAUSA ou SELECAO fora da barra
                ponto_anterior = None
        else:
            ponto_anterior = None
            modo_atual = "SEM MAO DETECTADA"

        # ------------------------------------------------------------------
        # Combina o canvas de desenho com o frame da câmera (overlay)
        # ------------------------------------------------------------------
        mascara_cinza = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        
        # Limiarização (Pré-processamento base exigido no item 2. OS REQUISITOS)
        _, mascara_inv = cv2.threshold(mascara_cinza, 10, 255, cv2.THRESH_BINARY_INV)
        mascara_inv = cv2.cvtColor(mascara_inv, cv2.COLOR_GRAY2BGR)

        frame_final = cv2.bitwise_and(frame, mascara_inv)
        frame_final = cv2.bitwise_or(frame_final, canvas)

        # HUD: modo atual e FPS (métricas usadas na seção de testes do trabalho)
        agora = time.time()
        fps = 1 / (agora - tempo_anterior) if agora != tempo_anterior else fps
        tempo_anterior = agora

        cv2.putText(frame_final, f"Modo: {modo_atual}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame_final, f"FPS: {int(fps)}", (LARGURA - 150, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ------------------------------------------------------------------
        # EXIBIÇÃO DAS JANELAS (Cumpre o requisito de Interface - "Antes" e "Depois")
        # ------------------------------------------------------------------
        # Janela principal (Resultado final sobreposto)
        cv2.imshow("1. Lousa Virtual (Resultado Final)", frame_final)
        
        # Janela secundária (Máscara de bits - O "processamento" por baixo dos panos)
        cv2.imshow("2. Processamento: Mascara de Bits", mascara_inv)
        
        # Janela terciária (O canvas isolado - as formas segmentadas sendo criadas)
        cv2.imshow("3. Processamento: Tracos puros (Canvas)", canvas)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q') or tecla == 27:  # 'q' ou ESC
            break
        elif tecla == ord('c'):
            canvas[:] = 0
        elif tecla == ord('s'):
            caminho = os.path.join(PASTA_SAIDA, "lousa_salva.png")
            cv2.imwrite(caminho, canvas)
            print(f"Lousa salva em: {caminho}")

    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()