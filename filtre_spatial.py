
from thymiodirect import Thymio
from thymiodirect.thymio_serial_ports import ThymioSerialPort
import numpy as np
import sys
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime



def ponderation(x, w):
    """
    Calcule la pondération des éléments : somme des produits x_i * w_i
    x : vecteur des entrées (liste ou array numpy)
    w : vecteur des poids (liste ou array numpy)
    Retourne la somme pondérée
    """
    x = np.array(x)
    w = np.array(w)
    if x.shape != w.shape:
        raise ValueError("Les vecteurs x et w doivent avoir la même forme")
    return np.dot(x, w)


def saturation(s):
    """Fonction de saturation linéaire. Limite les valeurs à l'intervalle [-1.0, 1.0]"""    
    return np.clip(s, -1.0, 1.0)


def activation_tanh(s):
    """Fonction d'activation tanh"""
    return np.tanh(s)


def perceptron_monocouche(x, w, activation_func):
    """
    Calcule la sortie d'un perceptron monocouche.
    x : vecteur d'entrée
    w : vecteur de poids
    activation_func : fonction d'activation à utiliser
    """
    somme = ponderation(x, w)
    return activation_func(somme)

def reseau_deux_couche(y1, y2, y3, y4, y5, w1, w2, w3, w4, w5, w6, w7, w8, w9, activation_func):

    """
    Calcule la sortie d'un réseau de neurones à deux couches.
    
    Première couche : 3 perceptrons
    - Perceptron 1 : reçoit sorties filtre y1 et y2 avec poids w1 w2
    - Perceptron 2 : reçoit sortie filtre y3 avec poids w3
    - Perceptron 3 : reçoit sortie filtre y4 et y5 avec poids w4 et w5

    Deuxième couche : 2 perceptrons
    -  perceptron 1 Reçoit les deux sorties de la première couche sortie perceptron 1 et perceptron 2 avec poids w6 et w7
    -  perceptron 2 Reçoit les deux sorties de la première couche sortie perceptron 2 et 3 avec poids w8 et w9
    les sorties sont appliquées aux moteurs du robot gauche et droite

    Retourne : (neurone1_couche1, neurone2_couche1, neurone3_couche1, output_moteur_gauche, output_moteur_droit)
    """
    
    # Première couche : 3 perceptrons
    neurone1_couche1 = perceptron_monocouche([y1, y2], [w1, w2], activation_func)
    neurone2_couche1 = perceptron_monocouche([y3], [w3], activation_func)
    neurone3_couche1 = perceptron_monocouche([y4, y5], [w4, w5], activation_func)
    
    # Deuxième couche : 2 perceptrons
    output_moteur_gauche = perceptron_monocouche([neurone1_couche1, neurone2_couche1], [w6, w7], activation_func)
    output_moteur_droit = perceptron_monocouche([neurone2_couche1, neurone3_couche1], [w8, w9], activation_func)
    
    return output_moteur_gauche, output_moteur_droit




def filtre(x1, x2, x3, x4, x5, activation_func):
    y1 = perceptron_monocouche([x1, x2],       [4, -4],      activation_func)
    y2 = perceptron_monocouche([x1, x2, x3],   [-2, 4, -2],  activation_func)
    y3 = perceptron_monocouche([x2, x3, x4],   [-2, 4, -2],  activation_func)
    y4 = perceptron_monocouche([x3, x4, x5],   [-2, 4, -2],  activation_func)
    y5 = perceptron_monocouche([x4, x5],       [-4, 4],      activation_func)
    return y1, y2, y3, y4, y5

def normalisation(x, x_min, x_max):
    """
    Normalise une valeur x dans l'intervalle [x_min, x_max] à l'intervalle [0, 1]
    x : valeur à normaliser
    x_min : valeur minimale de l'intervalle d'origine
    x_max : valeur maximale de l'intervalle d'origine
    Retourne la valeur normalisée entre 0 et 1
    """
    if x_max == x_min:
        raise ValueError("x_max doit être différent de x_min pour éviter la division par zéro")
    return (x - x_min) / (x_max - x_min)



def set_leds(th, id, R, G, B):
    src = """
        dc end_toc                  ; total size of event handler table
        dc _ev.init, init           ; id and address of init event
    end_toc:

    init:                           ; code executed on init event
        push.s 0                    ; initialize counter
        store counter
        push.s """
    src2="""
        store _userdata
        push.s _userdata
        push.s """
    src3="""
        store _userdata+1
        push.s _userdata+1
        push.s """
    src4="""
        store _userdata+2
        push.s _userdata+2
        callnat _nf."""
    src5="""
        stop                        ; stop program

    counter:
        equ _userdata+3
    """
    th.run_asm(id, src+str(B)+src2+str(G)+src3+str(R)+src4+'leds.top'+src5)

def on_comm_error(error):
    # loss of connection: display error and exit
    print(error)
    os._exit(1) # forced exit despite coroutines

# Variables globales pour le tracé
time_steps = []
sensor_1_values = []
sensor_2_values = []
sensor_3_values = []
sensor_4_values = []
sensor_5_values = []
output_1_values = []
output_2_values = []
output_3_values = []
output_4_values = []
output_5_values = []

## Thymio callback
def obs(node_id):
        global done

        if not(done):
            sensor_1 = th[node_id]["prox.horizontal"][0]  # Capteur1
            sensor_2 = th[node_id]["prox.horizontal"][1]  # Capteur2
            sensor_3 = th[node_id]["prox.horizontal"][2]  # Capteur3
            sensor_4 = th[node_id]["prox.horizontal"][3]  # Capteur4
            sensor_5 = th[node_id]["prox.horizontal"][4]  # Capteur5
            x = np.array([sensor_1, sensor_2, sensor_3, sensor_4, sensor_5])
            x_normalized = normalisation(x, 0, 4095)  # Normalisation des capteurs entre 0 et 1


            sorties_filtre = filtre(x_normalized[0], x_normalized[1], x_normalized[2], x_normalized[3], x_normalized[4], activation_func=saturation)

            # Appel du réseau multicouche avec les sorties du filtre
            # Poids du réseau : w1, w2, w3, w4, w5, w6, w7, w8, w9
            sorties_reseau = reseau_deux_couche(
                sorties_filtre[0], sorties_filtre[1], sorties_filtre[2], sorties_filtre[3], sorties_filtre[4],
                w1=-0.2, w2=0, w3=1.0, w4=0, w5=-0.2,
                w6=1.0, w7=2, w8=2, w9=1.0,
                activation_func=saturation
            )
           
            print(f"Capteurs: {sensor_1}, {sensor_2}, {sensor_3}, {sensor_4}, {sensor_5}")
            print(f"Entrées normalisées: {x_normalized}")
            print(f"Sorties filtre: {sorties_filtre}")
            print(f"Sorties réseau multicouche - Moteur gauche: {sorties_reseau[0]:.2f}, Moteur droit: {sorties_reseau[1]:.2f}")

            # Accumulation des données pour le tracé
            time_steps.append(len(time_steps))
            sensor_1_values.append(sensor_1)
            sensor_2_values.append(sensor_2)
            sensor_3_values.append(sensor_3)
            sensor_4_values.append(sensor_4)
            sensor_5_values.append(sensor_5)
            
            output_1_values.append(sorties_filtre[0])
            output_2_values.append(sorties_filtre[1])
            output_3_values.append(sorties_filtre[2])
            output_4_values.append(sorties_filtre[3])
            output_5_values.append(sorties_filtre[4])

            # Actuation : appliquer les sorties du réseau aux moteurs du robot
            motor_left_target = int(200 * sorties_reseau[0])   # Sortie du réseau pour le moteur gauche
            motor_right_target = int(200 * sorties_reseau[1])  # Sortie du réseau pour le moteur droit
            th[node_id]["motor.left.target"] = motor_left_target
            th[node_id]["motor.right.target"] = motor_right_target
            
            if th[node_id]["button.center"]:
                    print("button.center pressed")
                    #Arret du robot
                    th[node_id]["motor.left.target"] = 0
                    th[node_id]["motor.right.target"] = 0
                    set_leds(th, id, 0, 0, 0)
                    done = True



            
            

#################
## Code principal
#################
## Recherche du port
thymio_serial_ports = ThymioSerialPort.get_ports()
if len(thymio_serial_ports) > 0:
    serial_port = thymio_serial_ports[0].device
    print("Thymio serial ports:")
    for thymio_serial_port in thymio_serial_ports:
        print(" ", thymio_serial_port, thymio_serial_port.device)
else:
    print("Aucun port série Thymio trouvé. Vérifiez que le robot est connecté et réessayez.")
    sys.exit(1)

try:
    th = Thymio(use_tcp=False,
                    serial_port=serial_port,
                    refreshing_coverage={"prox.horizontal","prox.ground.delta", "button.center"},
                   )
        # constructor options: on_connect, on_disconnect, on_comm_error,
        # refreshing_rate, refreshing_coverage, discover_rate, loop
except Exception as error:
    print(error)
    exit(1)


th.on_comm_error = on_comm_error
th.connect()
id = th.first_node()
done = False
set_leds(th, id, 0, 0, 255)
th.set_variable_observer(id, obs)
print("Thymio executing code")

while not done:
    time.sleep(0.1)        #Sampling routine
print("Thymio disconnecting")
th.disconnect()

# Tracé des sorties d'activation et des capteurs après l'arrêt
if time_steps:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capteurs_et_sorties_suivi_{timestamp}.png"
    
    # Créer le dossier graphe s'il n'existe pas
    os.makedirs('graphe', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Tracé des 5 capteurs
    ax1.plot(time_steps, sensor_1_values, 'r-o', linewidth=2, markersize=3, label='Capteur 1')
    ax1.plot(time_steps, sensor_2_values, 'g-o', linewidth=2, markersize=3, label='Capteur 2')
    ax1.plot(time_steps, sensor_3_values, 'b-o', linewidth=2, markersize=3, label='Capteur 3')
    ax1.plot(time_steps, sensor_4_values, 'y-o', linewidth=2, markersize=3, label='Capteur 4')
    ax1.plot(time_steps, sensor_5_values, 'm-o', linewidth=2, markersize=3, label='Capteur 5')
    ax1.set_title('Valeurs des 5 capteurs proximité', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Temps (itérations)')
    ax1.set_ylabel('Valeur brute')
    ax1.legend(loc='best')
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax1.minorticks_on()
    
    # Tracé des 5 sorties du filtre spatial
    ax2.plot(time_steps, output_1_values, 'r-o', linewidth=2, markersize=3, label='Sortie 1')
    ax2.plot(time_steps, output_2_values, 'g-o', linewidth=2, markersize=3, label='Sortie 2')
    ax2.plot(time_steps, output_3_values, 'b-o', linewidth=2, markersize=3, label='Sortie 3')
    ax2.plot(time_steps, output_4_values, 'y-o', linewidth=2, markersize=3, label='Sortie 4')
    ax2.plot(time_steps, output_5_values, 'm-o', linewidth=2, markersize=3, label='Sortie 5')
    ax2.set_title('Sorties du filtre spatial ', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Temps (itérations)')
    ax2.set_ylabel('Sortie')
    ax2.legend(loc='best')
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax2.minorticks_on()

    plt.tight_layout()
    plt.savefig(f'graphe/{filename}')
    print(f"Graphique sauvegardé dans 'graphe/{filename}'")
else:
    print("Aucune donnée à tracer.")