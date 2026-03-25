import numpy as np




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


def activation_saturation(s):
    """
    Fonction d'activation de saturation linéaire.
    Limite les valeurs à l'intervalle [-1.0, 1.0]
    """
    return np.clip(s, -1.0, 1.0)


def perceptron_monocouche(x, w, activation_func):
    """
    Calcule la sortie d'un perceptron monocouche.
    x : vecteur d'entrée
    w : vecteur de poids
    activation_func : fonction d'activation à utiliser
    """
    somme = ponderation(x, w)
    return activation_func(somme)


# ============================================================================
# EXERCICE 1 : Perceptron monocouche avec 10 valeurs différentes de w1
# ============================================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Créer le vecteur d'entrée x1 de -2.0 à 2.0 avec incrément de 0.2
    x1 = np.arange(-2.0, 2.01, 0.2)
    
    # Créer 15 valeurs différentes de w1 dans l'intervalle [-1.0, 1.0]
    w1_values = np.linspace(-1.0, 1.0, 15)
    
    # Créer le graphique avec plusieurs courbes
    plt.figure(figsize=(12, 7))
    
    # Couleurs pour différencier les courbes
    colors = plt.cm.viridis(np.linspace(0, 1, 15))
    
    for i, w1 in enumerate(w1_values):
        # Calculer les sorties y1 pour chaque entrée x1 et chaque w1
        y1 = np.array([perceptron_monocouche([x], [w1], saturation) for x in x1])
        
        # Tracer la courbe
        plt.plot(x1, y1, 'o-', linewidth=2, markersize=4, color=colors[i], 
                label=f'w1 = {w1:.2f}')
    
    # Ajouter les lignes de référence
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    plt.grid(True, alpha=0.3)
    
    # Labels et titre
    plt.xlabel('x1 (Entrée)', fontsize=12)
    plt.ylabel('y1 (Sortie)', fontsize=12)
    plt.title('Perceptron Monocouche : Effet de 15 valeurs différentes de w1', fontsize=14)
    plt.legend(fontsize=9, loc='best', ncol=2)
    plt.ylim(-1.2, 1.2)
    plt.tight_layout()
    plt.show()
    
    # ========================================================================
    # Plot pour w1 = -0.5 avec les valeurs de x1
    # ========================================================================
    plt.figure(figsize=(10, 6))
    
    w1_special = -0.5
    y1_special = np.array([perceptron_monocouche([x], [w1_special], saturation) for x in x1])
    
    plt.plot(x1, y1_special, 'o-', linewidth=2, markersize=6, color='red', label=f'w1 = {w1_special}')
    
    # Ajouter les lignes de référence
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
    plt.grid(True, alpha=0.3)
    
    # Labels et titre
    plt.xlabel('x1 (Entrée)', fontsize=12)
    plt.ylabel('y1 (Sortie)', fontsize=12)
    plt.title(f'Perceptron Monocouche : w1 = {w1_special}\n', fontsize=14)
    plt.legend(fontsize=10, loc='best')
    plt.ylim(-1.2, 1.2)
    plt.tight_layout()
    plt.show()
    
    # Afficher les valeurs de w1 utilisées
    print("Valeurs de w1 utilisées :")
    print(w1_values)
    
    print(f"Plage d'entrées x1 : [{x1[0]}, {x1[-1]}] avec incrément de 0.2")