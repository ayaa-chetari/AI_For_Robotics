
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


def reseau_deux_couches(x1, x2, w11, w12, w21, w22,w23,w24, activation_func):
    """
    Calcule la sortie d'un réseau de neurones à deux couches.
    
    Première couche : 2 perceptrons
    - Perceptron 1 : reçoit x avec poids w11
    - Perceptron 2 : reçoit x avec poids w12
    
    Deuxième couche : 2 perceptrons
    - Reçoit les deux sorties de la première couche avec poids w21 et w22
    - Reçoit les deux sorties de la première couche avec poids w23 et w24

    x1, x2 : entrées (scalaire)
    w11, w12 : poids de la première couche
    w21, w22, w23, w24 : poids de la deuxième couche
    activation_func : fonction d'activation à utiliser
    
    Retourne : (y1, y2, y_final) où y1 et y2 sont les sorties de la première couche
               et y_final est la sortie de la deuxième couche
    """
    # Première couche : 2 perceptrons
    pre_y1 = perceptron_monocouche([x1], [w11], activation_func)
    pre_y2 = perceptron_monocouche([x2], [w12], activation_func)
    
    # Deuxième couche : 2 perceptrons qui reçoivent y1 et y2
    y1 = perceptron_monocouche([pre_y1, pre_y2], [w21, w22], activation_func)
    y2 = perceptron_monocouche([pre_y1, pre_y2], [w23, w24], activation_func)

    return pre_y1, pre_y2, y1, y2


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
sortie_g_values = []
sortie_d_values = []
sensor_1_values = []
sensor_2_values = []
sensor_3_values = []
motor_left_values = []
motor_right_values = []

## Thymio callback
def obs(node_id):
        global done

        if not(done):
            sensor_1 = th[node_id]["prox.horizontal"][2]  # Capteur1
            sensor_2 = th[node_id]["prox.horizontal"][3]  # Capteur2 

            x = np.array([sensor_1, sensor_2]) 
            x_normalized = normalisation(x, 0, 4300)  # Normalisation des capteurs entre 0 et 1


            sorties = reseau_deux_couches(x_normalized[0], x_normalized[1], w11=1.0, w12=1.0, w21=1.0, w22=-2.0, w23=-2.0, w24=1.0, activation_func=saturation)

            print(f"Capteurs: {sensor_1}, {sensor_2}")
            print(f"Entrées normalisées: {x_normalized}")
            print(f"Somme pondérée g: {sorties[0]:.2f}, d: {sorties[1]:.2f}, Sortie activation: {sorties[2]:.2f} {sorties[3]:.2f}")

            # Accumulation des données pour le tracé
            time_steps.append(len(time_steps))
            sortie_g_values.append(sorties[2])
            sortie_d_values.append(sorties[3])
            sensor_1_values.append(sensor_1)
            sensor_2_values.append(sensor_2)

            # Actuation : 
            motor_left_target = int(200 * sorties[2])  # Sortie du perceptron pour le moteur gauche
            motor_right_target = int(200 * sorties[3])  # Sortie du perceptron pour le moteur droit
            th[node_id]["motor.left.target"] = motor_left_target
            th[node_id]["motor.right.target"] = motor_right_target
            
            # Enregistrement des valeurs des moteurs
            motor_left_values.append(motor_left_target)
            motor_right_values.append(motor_right_target)
            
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
    
    # Créer le dossier multicouche s'il n'existe pas
    os.makedirs('multicouche', exist_ok=True)
    
    # Graphique 1 : Capteurs vs Sorties du réseau
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Tracé des capteurs
    ax1.plot(time_steps, sensor_1_values, 'b-o', linewidth=2, markersize=4, label='Capteur 1 (droit)')
    ax1.plot(time_steps, sensor_2_values, 'r-o', linewidth=2, markersize=4, label='Capteur 2 (gauche)')
    ax1.set_title('Valeurs des capteurs de proximité', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Temps (itérations)')
    ax1.set_ylabel('Valeur brute')
    ax1.legend(loc='best')
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax1.minorticks_on()
    
    # Tracé des sorties d'activation (deuxième couche)
    ax2.plot(time_steps, sortie_g_values, 'g-o', linewidth=2, markersize=4, label='Sortie réseau gauche')
    ax2.plot(time_steps, sortie_d_values, 'm-o', linewidth=2, markersize=4, label='Sortie réseau droite')
    ax2.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax2.set_title('Sorties du réseau (activation saturation)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Temps (itérations)')
    ax2.set_ylabel('Sortie')
    ax2.legend(loc='best')
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax2.minorticks_on()
    ax2.set_ylim(-1.2, 1.2)

    plt.tight_layout()
    filename1 = f"multicouche/sorties_reseau_{timestamp}.png"
    plt.savefig(filename1)
    print(f"Graphique sauvegardé dans '{filename1}'")
    plt.close()
    
    print("Graphique généré dans le dossier 'multicouche'")
else:
    print("Aucune donnée à tracer.")