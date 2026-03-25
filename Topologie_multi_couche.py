import numpy as np
import matplotlib.pyplot as plt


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


def reseau_deux_couches(x, w11, w12, w21, w22, activation_func):
    """
    Calcule la sortie d'un réseau de neurones à deux couches.
    
    Première couche : 2 perceptrons
    - Perceptron 1 : reçoit x avec poids w11
    - Perceptron 2 : reçoit x avec poids w12
    
    Deuxième couche : 1 perceptron
    - Reçoit les deux sorties de la première couche avec poids w21 et w22
    
    x : entrée (scalaire)
    w11, w12 : poids de la première couche
    w21, w22 : poids de la deuxième couche
    activation_func : fonction d'activation à utiliser
    
    Retourne : (y1, y2, y_final) où y1 et y2 sont les sorties de la première couche
               et y_final est la sortie de la deuxième couche
    """
    # Première couche : 2 perceptrons
    y1 = perceptron_monocouche([x], [w11], activation_func)
    y2 = perceptron_monocouche([x], [w12], activation_func)
    
    # Deuxième couche : 1 perceptron qui reçoit y1 et y2
    y_final = perceptron_monocouche([y1, y2], [w21, w22], activation_func)
    
    return y1, y2, y_final


# ============================================================================
# EXERCICE 2 : Réseau à deux couches
# ============================================================================

if __name__ == "__main__":
    
    # Poids du réseau
    w11 = 1.0
    w12 = 0.5
    w21 = 1.0
    w22 = -1.0
    
    # Créer le vecteur d'entrée x1 de -2.0 à 2.0 avec incrément de 0.2
    x1 = np.arange(-2.0, 2.01, 0.2)
    
    # Calculer les sorties pour chaque entrée
    y1_values = []  # Sorties du premier perceptron de la première couche
    y2_values = []  # Sorties du deuxième perceptron de la première couche
    y_final_values = []  # Sorties de la deuxième couche
    
    print("=" * 80)
    print("RÉSEAU À DEUX COUCHES")
    print("=" * 80)
    print(f"\nPoids de la première couche : w11 = {w11}, w12 = {w12}")
    print(f"Poids de la deuxième couche : w21 = {w21}, w22 = {w22}")
    print(f"Fonction d'activation : saturation")
    print("\n" + "-" * 80)
    print(f"{'x1':>8} | {'y1 (w11=1.0)':>15} | {'y2 (w12=0.5)':>15} | {'y_final':>15}")
    print("-" * 80)
    
    for x in x1:
        y1, y2, y_final = reseau_deux_couches(x, w11, w12, w21, w22, saturation)
        y1_values.append(y1)
        y2_values.append(y2)
        y_final_values.append(y_final)
        print(f"{x:>8.1f} | {y1:>15.6f} | {y2:>15.6f} | {y_final:>15.6f}")
    
    print("-" * 80)
    
    # Créer les graphiques
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Graphique 1 : Sorties de la première couche
    axes[0].plot(x1, y1_values, 'b-o', linewidth=2, markersize=5, label=f'y1 (w11 = {w11})')
    axes[0].plot(x1, y2_values, 'r-s', linewidth=2, markersize=5, label=f'y2 (w12 = {w12})')
    axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[0].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlabel('x1 (Entrée)', fontsize=12)
    axes[0].set_ylabel('Sortie', fontsize=12)
    axes[0].set_title('Couche d\'entrée : Sorties des 2 neurones', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].set_ylim(-1.1, 1.1)
    
    # Graphique 2 : Sortie de la deuxième couche
    axes[1].plot(x1, y_final_values, 'g-^', linewidth=2.5, markersize=6, label='y_final')
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1].axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlabel('x1 (Entrée)', fontsize=12)
    axes[1].set_ylabel('Sortie', fontsize=12)
    axes[1].set_title(f'Couche de sortie : y_final', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].set_ylim(-1.1, 1.1)
    
    plt.tight_layout()
    plt.show()
    
    # ========================================================================
    # Graphique consolidé : Toutes les sorties sur un même graphique
    # ========================================================================
    plt.figure(figsize=(12, 7))
    
    plt.plot(x1, y1_values, 'b-o', linewidth=2, markersize=5, label=f'y1 (couche entrée, w11 = {w11})')
    plt.plot(x1, y2_values, 'r-s', linewidth=2, markersize=5, label=f'y2 (couche entrée, w12 = {w12})')
    plt.plot(x1, y_final_values, 'g-^', linewidth=2.5, markersize=6, label=f'y_final (couche sortie)')
    
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    plt.grid(True, alpha=0.3)
    
    plt.xlabel('x1 (Entrée)', fontsize=12)
    plt.ylabel('Sortie', fontsize=12)
    plt.title('Réseau multi-couches : Sorties des neurones de la couche d\'entrée et de sortie\nFonction d\'activation = saturation', fontsize=14)
    plt.legend(fontsize=10, loc='best')
    plt.ylim(-1.2, 1.2)
    plt.tight_layout()
    plt.show()
    
    print("\nGraphiques générés avec succès !")