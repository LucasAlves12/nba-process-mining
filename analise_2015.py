"""
Análise de Process Mining - NBA Event Log 2015
Este script realiza análises completas do log de eventos de 2015.
Foca em Stephen Curry (MVP da temporada) e LeBron James.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Configurações
sns.set(style="whitegrid")
LOG_FILE = 'event_log_2015.csv'
OUTPUT_PREFIX = '2015_'

print("=" * 80)
print("ANÁLISE DE PROCESS MINING - NBA 2015")
print("=" * 80)

# ============================================================================
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ============================================================================
print("\n[1/6] Carregando dados...")
df = pd.read_csv(LOG_FILE)
df['timestamp_td'] = pd.to_timedelta(df['timestamp'])
df = df.sort_values(by=['case_id', 'period', 'timestamp_td'])

n_cases = df['case_id'].nunique()
n_events = len(df)
n_activities = df['activity'].nunique()
avg_events_per_case = n_events / n_cases

print(f"✓ Dados carregados com sucesso!")
print(f"  - Total de jogos (cases): {n_cases}")
print(f"  - Total de eventos: {n_events:,}")
print(f"  - Tipos de atividades: {n_activities}")
print(f"  - Média de eventos por jogo: {avg_events_per_case:.2f}")

# ============================================================================
# 2. ANÁLISE DE CONSUMO DE TEMPO E GARGALOS
# ============================================================================
print("\n[2/6] Analisando consumo de tempo e gargalos...")

# Top atividades
top_activities = df['activity'].value_counts().head(15)

# Identificar gargalos
gargalos_keywords = ['Foul', 'Turnover', 'Timeout', 'Violation', 'Review', 'Challenge']
df['is_gargalo'] = df['activity'].str.contains('|'.join(gargalos_keywords), case=False, na=False)
total_gargalos = df['is_gargalo'].sum()
pct_gargalos = (total_gargalos / len(df)) * 100

print(f"  - Total de gargalos: {total_gargalos:,} ({pct_gargalos:.2f}%)")

# Gráfico 1: Top 15 Atividades
# plt.figure(figsize=(12, 8))
# sns.barplot(x=top_activities.values, y=top_activities.index, palette="viridis")
# plt.title("Top 15 Atividades Mais Frequentes - 2015", fontsize=16, fontweight='bold')
# plt.xlabel("Número de Eventos", fontsize=12)
# plt.ylabel("Atividade", fontsize=12)
# plt.tight_layout()
# plt.savefig(f'{OUTPUT_PREFIX}top_activities.png', dpi=300)
# plt.close()

# Gráfico 2: Distribuição de Gargalos
gargalos_counts = {}
for keyword in gargalos_keywords:
    count = df['activity'].str.contains(keyword, case=False, na=False).sum()
    if count > 0:
        gargalos_counts[keyword] = count

# if gargalos_counts:
#     plt.figure(figsize=(10, 6))
#     plt.bar(gargalos_counts.keys(), gargalos_counts.values(), color='coral', edgecolor='black')
#     plt.title("Distribuição de Gargalos (Interrupções) - 2015", fontsize=16, fontweight='bold')
#     plt.xlabel("Tipo de Gargalo", fontsize=12)
#     plt.ylabel("Número de Eventos", fontsize=12)
#     plt.xticks(rotation=45, ha='right')
#     plt.tight_layout()
#     plt.savefig(f'{OUTPUT_PREFIX}gargalos.png', dpi=300)
#     plt.close()

# Gráfico 3: Gargalos por Período
gargalos_df = df[df['is_gargalo']]
gargalos_por_periodo = gargalos_df.groupby('period').size()

# if not gargalos_por_periodo.empty:
#     plt.figure(figsize=(10, 6))
#     periods = sorted(gargalos_por_periodo.index)
#     values = [gargalos_por_periodo[p] for p in periods]
#     plt.plot(periods, values, marker='o', linewidth=2, markersize=10, color='red')
#     plt.fill_between(periods, values, alpha=0.3, color='red')
#     plt.title("Evolução de Gargalos por Período - 2015", fontsize=16, fontweight='bold')
#     plt.xlabel("Período", fontsize=12)
#     plt.ylabel("Número de Gargalos", fontsize=12)
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(f'{OUTPUT_PREFIX}gargalos_periodo.png', dpi=300)
#     plt.close()

print(f"✓ Análise de gargalos concluída (3 gráficos gerados)")

# ============================================================================
# 3. ANÁLISE GERAL DO PROCESSO
# ============================================================================
print("\n[3/6] Gerando visualizações do processo...")

# Case Length Distribution
case_lengths = df.groupby('case_id').size()

# plt.figure(figsize=(10, 6))
# sns.histplot(case_lengths, bins=30, kde=True, color='skyblue')
# plt.title("Distribuição de Eventos por Jogo - 2015", fontsize=16, fontweight='bold')
# plt.xlabel("Número de Eventos", fontsize=12)
# plt.ylabel("Frequência (Jogos)", fontsize=12)
# plt.tight_layout()
# plt.savefig(f'{OUTPUT_PREFIX}case_length_dist.png', dpi=300)
# plt.close()

# Direct Follower Matrix (top 7 activities)
# top_7_activities = df['activity'].value_counts().head(7).index.tolist()
# df_top = df[df['activity'].isin(top_7_activities)].copy()
# df_top['next_activity'] = df_top.groupby('case_id')['activity'].shift(-1)
# df_matrix = df_top.groupby(['activity', 'next_activity']).size().unstack(fill_value=0)

# plt.figure(figsize=(10, 8))
# sns.heatmap(df_matrix, annot=True, fmt='d', cmap="YlGnBu", linewidths=.5)
# plt.title("Direct Follower Matrix (Top 7 Activities) - 2015", fontsize=16, fontweight='bold')
# plt.ylabel("Source Activity", fontsize=12)
# plt.xlabel("Target Activity", fontsize=12)
# plt.tight_layout()
# plt.savefig(f'{OUTPUT_PREFIX}process_heatmap.png', dpi=300)
# plt.close()

print(f"✓ Visualizações do processo geradas (2 gráficos)")

# ============================================================================
# 4. MAPA DE ARREMESSOS - TODOS OS JOGADORES
# ============================================================================
print("\n[4/6] Analisando arremessos...")

all_shots = df[
    (df['activity'].str.contains('Shot', case=False, na=False)) & 
    (df['x'].notna()) & 
    (df['y'].notna())
].copy()

if len(all_shots) > 0:
    made_shots = all_shots[all_shots['result'] == 'Made']
    missed_shots = all_shots[all_shots['result'] == 'Missed']
    
    print(f"  - Total de arremessos: {len(all_shots):,}")
    print(f"  - Convertidos: {len(made_shots):,} ({len(made_shots)/len(all_shots)*100:.1f}%)")
    print(f"  - Errados: {len(missed_shots):,} ({len(missed_shots)/len(all_shots)*100:.1f}%)")
    
    # Mapa de arremessos completo
    # fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    # 
    # # Scatter plot
    # ax1 = axes[0]
    # sns.scatterplot(data=all_shots, x='x', y='y', hue='result',
    #                 palette={'Made': 'green', 'Missed': 'red'},
    #                 alpha=0.4, s=20, ax=ax1)
    # ax1.set_title('Mapa de Arremessos - 2015', fontsize=16, fontweight='bold')
    # ax1.set_xlabel('Posição X na Quadra (pés)', fontsize=12)
    # ax1.set_ylabel('Posição Y na Quadra (pés)', fontsize=12)
    # ax1.legend(title='Resultado', fontsize=10)
    # ax1.grid(True, alpha=0.3)
    # 
    # # Hexbin
    # ax2 = axes[1]
    # hexbin = ax2.hexbin(all_shots['x'], all_shots['y'], gridsize=30, 
    #                     cmap='YlOrRd', mincnt=1)
    # ax2.set_title('Densidade de Arremessos - 2015', fontsize=16, fontweight='bold')
    # ax2.set_xlabel('Posição X na Quadra (pés)', fontsize=12)
    # ax2.set_ylabel('Posição Y na Quadra (pés)', fontsize=12)
    # plt.colorbar(hexbin, ax=ax2, label='Número de Arremessos')
    # 
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}mapa_arremessos_completo.png', dpi=300, bbox_inches='tight')
    # plt.close()
    
    # Comparação convertidos vs errados
    # fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    # 
    # ax1 = axes[0]
    # hexbin1 = ax1.hexbin(made_shots['x'], made_shots['y'], gridsize=30, 
    #                      cmap='Greens', mincnt=1)
    # ax1.set_title(f'Arremessos CONVERTIDOS - 2015\n({len(made_shots):,} arremessos)', 
    #               fontsize=16, fontweight='bold', color='green')
    # ax1.set_xlabel('Posição X', fontsize=12)
    # ax1.set_ylabel('Posição Y', fontsize=12)
    # plt.colorbar(hexbin1, ax=ax1, label='Frequência')
    # 
    # ax2 = axes[1]
    # hexbin2 = ax2.hexbin(missed_shots['x'], missed_shots['y'], gridsize=30, 
    #                      cmap='Reds', mincnt=1)
    # ax2.set_title(f'Arremessos ERRADOS - 2015\n({len(missed_shots):,} arremessos)', 
    #               fontsize=16, fontweight='bold', color='red')
    # ax2.set_xlabel('Posição X', fontsize=12)
    # ax2.set_ylabel('Posição Y', fontsize=12)
    # plt.colorbar(hexbin2, ax=ax2, label='Frequência')
    # 
    # plt.suptitle('Comparação: Distribuição Espacial dos Arremessos - 2015', 
    #              fontsize=18, fontweight='bold', y=1.02)
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}comparacao_convertidos_errados.png', dpi=300, bbox_inches='tight')
    # plt.close()
    
    # Taxa de conversão por região
    # x_bins = np.linspace(all_shots['x'].min(), all_shots['x'].max(), 15)
    # y_bins = np.linspace(all_shots['y'].min(), all_shots['y'].max(), 15)
    # all_shots['x_bin'] = pd.cut(all_shots['x'], bins=x_bins)
    # all_shots['y_bin'] = pd.cut(all_shots['y'], bins=y_bins)
    # 
    # conversion_rate = all_shots.groupby(['x_bin', 'y_bin']).apply(
    #     lambda x: (x['result'] == 'Made').sum() / len(x) * 100 if len(x) > 5 else np.nan
    # ).reset_index(name='fg_pct')
    # 
    # pivot_data = conversion_rate.pivot_table(
    #     values='fg_pct', index='y_bin', columns='x_bin', aggfunc='mean'
    # )
    # 
    # plt.figure(figsize=(14, 10))
    # sns.heatmap(pivot_data, cmap='RdYlGn', center=45, vmin=0, vmax=100,
    #             annot=False, cbar_kws={'label': 'Field Goal % (FG%)'}, linewidths=0.5)
    # plt.title('Taxa de Conversão por Região da Quadra - 2015', fontsize=16, fontweight='bold')
    # plt.xlabel('Posição X', fontsize=12)
    # plt.ylabel('Posição Y', fontsize=12)
    # plt.xticks([])
    # plt.yticks([])
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}taxa_conversao_por_regiao.png', dpi=300, bbox_inches='tight')
    # plt.close()
    # 
    # print(f"✓ Análise de arremessos concluída (4 gráficos gerados)")
    
    # ========================================================================
    # 4.1 ANÁLISE DE DISTÂNCIA: ARREMESSOS DE 3 PONTOS (dist >= 24 pés)
    # FILTRADO APENAS PARA S. CURRY
    # ========================================================================
    print("\n[4.1/6] Análise de arremessos por distância (3PT vs 2PT) - S. Curry...")
    
    # Filtrar apenas arremessos do S. Curry
    all_shots = all_shots[all_shots['player'] == 'S. Curry'].copy()
    
    if len(all_shots) == 0:
        print("  ⚠ Nenhum arremesso de S. Curry encontrado")
    else:
        print(f"  - Total de arremessos de S. Curry: {len(all_shots):,}")
    
    # Classificar arremessos por distância
    all_shots['shot_type'] = all_shots['dist'].apply(lambda x: '3PT' if x >= 24 else '2PT')
    
    # Estatísticas gerais
    three_pt_shots = all_shots[all_shots['shot_type'] == '3PT']
    two_pt_shots = all_shots[all_shots['shot_type'] == '2PT']
    
    pct_3pt = (len(three_pt_shots) / len(all_shots)) * 100
    pct_2pt = (len(two_pt_shots) / len(all_shots)) * 100
    
    print(f"\n  📊 DISTRIBUIÇÃO POR TIPO DE ARREMESSO (baseado em distância):")
    print(f"     Arremessos de 3PT (dist >= 24 pés): {len(three_pt_shots):,} ({pct_3pt:.1f}%)")
    print(f"     Arremessos de 2PT (dist < 24 pés): {len(two_pt_shots):,} ({pct_2pt:.1f}%)")
    
    # Estatísticas de conversão para 3PT
    three_made = three_pt_shots[three_pt_shots['result'] == 'Made']
    three_missed = three_pt_shots[three_pt_shots['result'] == 'Missed']
    three_fg_pct = (len(three_made) / len(three_pt_shots) * 100) if len(three_pt_shots) > 0 else 0
    
    print(f"\n  🎯 ARREMESSOS DE 3 PONTOS:")
    print(f"     Total: {len(three_pt_shots):,}")
    print(f"     Convertidos: {len(three_made):,} ({len(three_made)/len(three_pt_shots)*100:.1f}%)")
    print(f"     Errados: {len(three_missed):,} ({len(three_missed)/len(three_pt_shots)*100:.1f}%)")
    print(f"     3PT%: {three_fg_pct:.1f}%")
    
    # Estatísticas de conversão para 2PT
    two_made = two_pt_shots[two_pt_shots['result'] == 'Made']
    two_missed = two_pt_shots[two_pt_shots['result'] == 'Missed']
    two_fg_pct = (len(two_made) / len(two_pt_shots) * 100) if len(two_pt_shots) > 0 else 0
    
    print(f"\n  🏀 ARREMESSOS DE 2 PONTOS:")
    print(f"     Total: {len(two_pt_shots):,}")
    print(f"     Convertidos: {len(two_made):,} ({len(two_made)/len(two_pt_shots)*100:.1f}%)")
    print(f"     Errados: {len(two_missed):,} ({len(two_missed)/len(two_pt_shots)*100:.1f}%)")
    print(f"     2PT%: {two_fg_pct:.1f}%")
    
    # Gráfico 1: Distribuição de tipos de arremesso
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Gráfico de pizza - Distribuição geral
    ax1 = axes[0]
    sizes = [len(three_pt_shots), len(two_pt_shots)]
    labels = ['3PT', '2PT']
    colors = ['#FF6B6B', '#4ECDC4']
    explode = (0.05, 0)
    ax1.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    ax1.set_title('Distribuição de Arremessos\npor Distância', fontsize=14, fontweight='bold')
    
    # Gráfico de barras - Taxa de conversão
    ax2 = axes[1]
    shot_types = ['3PT', '2PT']
    fg_percentages = [three_fg_pct, two_fg_pct]
    bars = ax2.bar(shot_types, fg_percentages, color=colors, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Taxa de Conversão (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Taxa de Conversão por Tipo', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, max(fg_percentages) * 1.2])
    ax2.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, fg_percentages):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Gráfico de barras empilhadas - Volume
    ax3 = axes[2]
    made_counts = [len(three_made), len(two_made)]
    missed_counts = [len(three_missed), len(two_missed)]
    x = np.arange(len(shot_types))
    width = 0.6
    
    bars1 = ax3.bar(x, made_counts, width, label='Convertidos', color='green', alpha=0.8)
    bars2 = ax3.bar(x, missed_counts, width, bottom=made_counts, label='Errados', 
                    color='red', alpha=0.8)
    
    ax3.set_ylabel('Número de Arremessos', fontsize=12, fontweight='bold')
    ax3.set_title('Volume de Arremessos', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(shot_types)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # Adicionar valores nas barras
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        # Convertidos
        height1 = bar1.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1/2,
                f'{int(height1):,}', ha='center', va='center', 
                fontweight='bold', fontsize=10, color='white')
        # Errados
        height2 = bar2.get_height()
        ax3.text(bar2.get_x() + bar2.get_width()/2., height1 + height2/2,
                f'{int(height2):,}', ha='center', va='center', 
                fontweight='bold', fontsize=10, color='white')
    
    plt.suptitle('Análise de Arremessos por Distância - S. Curry 2015 (dist >= 24 pés = 3PT)', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_PREFIX}analise_distancia_arremessos_curry.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Gráfico 2: Mapa espacial 3PT vs 2PT
    plt.figure(figsize=(12, 10))
    sns.scatterplot(data=all_shots, x='x', y='y', hue='shot_type',
                    palette={'3PT': '#FF6B6B', '2PT': '#4ECDC4'},
                    alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
    plt.title('Mapa de Arremessos: 3PT vs 2PT - S. Curry 2015', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Posição X na Quadra (pés)', fontsize=12)
    plt.ylabel('Posição Y na Quadra (pés)', fontsize=12)
    plt.legend(title='Tipo de Arremesso', fontsize=12, title_fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_PREFIX}mapa_3pt_vs_2pt_curry.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Análise de distância (S. Curry) concluída (2 gráficos gerados)")
    
    
else:
    print("  ⚠ Nenhum arremesso com coordenadas encontrado")

# ============================================================================
# 5. ANÁLISE DE JOGADORES INDIVIDUAIS (CURRY E LEBRON)
# ============================================================================
print("\n[5/6] Analisando jogadores individuais...")

# Função para analisar jogador
def analisar_jogador(df, nome_jogador, cor='#FFC72C', titulo_extra=''):
    df_jogador = df[df['player'] == nome_jogador].copy()
    
    if df_jogador.empty:
        print(f"  ⚠ Jogador {nome_jogador} não encontrado")
        return False
    
    print(f"\n  Analisando: {nome_jogador}")
    print(f"  - Total de eventos: {len(df_jogador)}")
    
    # Activity counts
    activity_counts = df_jogador['activity'].value_counts().head(10)
    
    # Shooting stats
    shots = df_jogador[df_jogador['activity'].str.contains("Shot", case=False, na=False)]
    made = shots[shots['result'] == 'Made'].shape[0]
    total = len(shots)
    fg_pct = (made / total * 100) if total > 0 else 0
    print(f"  - FG%: {fg_pct:.1f}% ({made}/{total})")
    
    # Bar chart
    # plt.figure(figsize=(10, 6))
    # sns.barplot(x=activity_counts.values, y=activity_counts.index, color=cor)
    # plt.title(f"Top 10 Atividades: {nome_jogador}{titulo_extra}", fontsize=16, fontweight='bold')
    # plt.xlabel("Frequência", fontsize=12)
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}{nome_jogador.replace(". ", "_")}_activities.png', dpi=300)
    # plt.close()
    
    # Process flow heatmap
    df_jogador['next_activity'] = df_jogador.groupby('case_id')['activity'].shift(-1)
    matrix = df_jogador.groupby(['activity', 'next_activity']).size().unstack(fill_value=0)
    
    top_acts = activity_counts.index.tolist()
    valid_acts = [act for act in top_acts if act in matrix.index and act in matrix.columns]
    
    # if len(valid_acts) > 1:
    #     matrix_filtered = matrix.loc[valid_acts, valid_acts]
    #     plt.figure(figsize=(10, 8))
    #     sns.heatmap(matrix_filtered, annot=True, fmt='d', cmap="Oranges", linewidths=.5)
    #     plt.title(f"Process Flow: {nome_jogador}", fontsize=16, fontweight='bold')
    #     plt.tight_layout()
    #     plt.savefig(f'{OUTPUT_PREFIX}{nome_jogador.replace(". ", "_")}_heatmap.png', dpi=300)
    #     plt.close()
    
    # Shot chart
    shot_data = df_jogador[(df_jogador['activity'].str.contains("Shot")) & 
                           (df_jogador['x'].notnull())]
    
    # if not shot_data.empty:
    #     plt.figure(figsize=(10, 8))
    #     sns.scatterplot(data=shot_data, x='x', y='y', hue='result',
    #                     palette={'Made': 'green', 'Missed': 'red'}, alpha=0.5, s=30)
    #     plt.title(f"Shot Selection Map: {nome_jogador}", fontsize=16, fontweight='bold')
    #     plt.xlabel("Court Width Position", fontsize=12)
    #     plt.ylabel("Court Length Position", fontsize=12)
    #     plt.legend(title="Shot Result")
    #     plt.tight_layout()
    #     plt.savefig(f'{OUTPUT_PREFIX}{nome_jogador.replace(". ", "_")}_shotchart.png', dpi=300)
    #     plt.close()
    #     print(f"  ✓ 3 gráficos gerados")
    # else:
    #     print(f"  ✓ 2 gráficos gerados (sem shot chart)")
    
    return True

# Análise Stephen Curry (MVP 2014-15)
analisar_jogador(df, 'S. Curry', cor='#FFC72C', titulo_extra=' (2014-15 MVP)')

# Análise LeBron James
analisar_jogador(df, 'L. James', cor='#860038', titulo_extra='')

# Se os jogadores não foram encontrados, analisa os top 2
if not (df['player'] == 'S. Curry').any() and not (df['player'] == 'L. James').any():
    print("\n  ⚠ Jogadores esperados não encontrados. Analisando os 2 jogadores mais ativos...")
    top_players = df['player'].value_counts().head(2).index.tolist()
    for jogador in top_players:
        analisar_jogador(df, jogador)

# ============================================================================
# 6. ANÁLISE COMPARATIVA: TIMBERWOLVES VS WARRIORS
# ============================================================================
print("\n[6/7] Análise comparativa de times...")

def analisar_time(df, nome_time, cor_primaria='blue'):
    """Analisa estatísticas de um time específico"""
    df_time = df[df['team'] == nome_time].copy()
    
    if df_time.empty:
        print(f"  ⚠ Time {nome_time} não encontrado")
        return None
    
    # Estatísticas de arremesso
    shots = df_time[df_time['activity'].str.contains("Shot", case=False, na=False)]
    made = shots[shots['result'] == 'Made'].shape[0]
    missed = shots[shots['result'] == 'Missed'].shape[0]
    total = made + missed
    fg_pct = (made / total * 100) if total > 0 else 0
    
    
    stats = {
        'team': nome_time,
        'total_events': len(df_time),
        'total_shots': total,
        'made': made,
        'missed': missed,
        'fg_pct': fg_pct,
        'cor': cor_primaria
    }
    
    return stats

# Analisar ambos os times
print("\n  📊 MINNESOTA TIMBERWOLVES vs GOLDEN STATE WARRIORS")
print("  " + "-" * 70)

wolves_stats = analisar_time(df, 'MIN', cor_primaria='#0C2340')  # Azul escuro Wolves
warriors_stats = analisar_time(df, 'GSW', cor_primaria='#FFC72C')  # Ouro Warriors

# Se não encontrar, tentar nomes alternativos
if wolves_stats is None:
    wolves_stats = analisar_time(df, 'Minnesota Timberwolves', cor_primaria='#0C2340')
if warriors_stats is None:
    warriors_stats = analisar_time(df, 'Golden State Warriors', cor_primaria='#FFC72C')

if wolves_stats and warriors_stats:
    # Imprimir estatísticas
    print(f"\n  🐺 MINNESOTA TIMBERWOLVES:")
    print(f"     Total de eventos: {wolves_stats['total_events']:,}")
    print(f"     Total de arremessos: {wolves_stats['total_shots']:,}")
    print(f"     FG%: {wolves_stats['fg_pct']:.1f}% ({wolves_stats['made']}/{wolves_stats['total_shots']})")
    
    print(f"\n  🏆 GOLDEN STATE WARRIORS:")
    print(f"     Total de eventos: {warriors_stats['total_events']:,}")
    print(f"     Total de arremessos: {warriors_stats['total_shots']:,}")
    print(f"     FG%: {warriors_stats['fg_pct']:.1f}% ({warriors_stats['made']}/{warriors_stats['total_shots']})")
    
    # Diferença
    diff_fg = warriors_stats['fg_pct'] - wolves_stats['fg_pct']
    
    print(f"\n  📈 DIFERENÇA (Warriors - Wolves):")
    print(f"     FG%: {diff_fg:+.1f}%")
    
    # Gráfico 1: Comparação FG%
    # fig, axe = plt.subplots(figsize=(18, 6))
    # 
    # # FG% Total
    # ax1 = axe
    # teams = ['Timberwolves', 'Warriors']
    # fg_values = [wolves_stats['fg_pct'], warriors_stats['fg_pct']]
    # colors = [wolves_stats['cor'], warriors_stats['cor']]
    # bars = ax1.bar(teams, fg_values, color=colors, edgecolor='black', linewidth=2)
    # ax1.set_ylabel('Field Goal %', fontsize=12, fontweight='bold')
    # ax1.set_title('Field Goal % (FG%)', fontsize=14, fontweight='bold')
    # ax1.set_ylim([0, max(fg_values) * 1.2])
    # ax1.grid(axis='y', alpha=0.3)
    # # Adicionar valores nas barras
    # for bar, val in zip(bars, fg_values):
    #     height = bar.get_height()
    #     ax1.text(bar.get_x() + bar.get_width()/2., height,
    #             f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    # 
    # 
    # plt.suptitle('Comparação de Eficiência: Timberwolves vs Warriors (2015)', 
    #              fontsize=16, fontweight='bold', y=1.02)
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}comparacao_times.png', dpi=300, bbox_inches='tight')
    # plt.close()
    
    # Gráfico 2: Volume de Arremessos
    # fig, ax = plt.subplots(figsize=(10, 6))
    # 
    # x = np.arange(2)
    # width = 0.35
    # 
    # made_values = [wolves_stats['made'], warriors_stats['made']]
    # missed_values = [wolves_stats['missed'], warriors_stats['missed']]
    # 
    # bars1 = ax.bar(x - width/2, made_values, width, label='Convertidos', 
    #                color='green', alpha=0.8, edgecolor='black')
    # bars2 = ax.bar(x + width/2, missed_values, width, label='Errados', 
    #                color='red', alpha=0.8, edgecolor='black')
    # 
    # ax.set_ylabel('Número de Arremessos', fontsize=12, fontweight='bold')
    # ax.set_title('Volume de Arremessos: Timberwolves vs Warriors (2015)', 
    #              fontsize=14, fontweight='bold')
    # ax.set_xticks(x)
    # ax.set_xticklabels(teams)
    # ax.legend()
    # ax.grid(axis='y', alpha=0.3)
    # 
    # # Adicionar valores nas barras
    # for bars in [bars1, bars2]:
    #     for bar in bars:
    #         height = bar.get_height()
    #         ax.text(bar.get_x() + bar.get_width()/2., height,
    #                f'{int(height):,}', ha='center', va='bottom', fontweight='bold')
    # 
    # plt.tight_layout()
    # plt.savefig(f'{OUTPUT_PREFIX}volume_arremessos_times.png', dpi=300, bbox_inches='tight')
    # plt.close()
    # 
    # print(f"\n  ✓ Análise comparativa concluída (2 gráficos gerados)")
else:
    print("  ⚠ Não foi possível completar a análise comparativa")
    wolves_stats = None
    warriors_stats = None

# ============================================================================
# 7. RELATÓRIO FINAL
# ============================================================================
print("\n[7/7] Gerando relatório final...")

# Estatísticas gerais de arremesso
shots_total = df[df['activity'].str.contains("Shot", case=False, na=False)]
made_total = shots_total[shots_total['result'] == 'Made'].shape[0]
total_shots = len(shots_total)
fg_percent_total = (made_total / total_shots * 100) if total_shots > 0 else 0

print("\n" + "=" * 80)
print("RELATÓRIO FINAL - NBA 2015")
print("=" * 80)
print(f"Jogos analisados: {n_cases}")
print(f"Total de eventos: {n_events:,}")
print(f"Tipos de atividades: {n_activities}")
print(f"Eventos por jogo (média): {avg_events_per_case:.2f}")
print(f"Total de arremessos: {total_shots:,}")
print(f"Field Goal % geral: {fg_percent_total:.1f}%")
print(f"Gargalos identificados: {total_gargalos:,} ({pct_gargalos:.2f}%)")

if wolves_stats and warriors_stats:
    print("\n" + "-" * 80)
    print("COMPARAÇÃO DE TIMES:")
    print(f"  Timberwolves FG%: {wolves_stats['fg_pct']:.1f}%")
    print(f"  Warriors FG%: {warriors_stats['fg_pct']:.1f}%")
    print(f"  Diferença: {warriors_stats['fg_pct'] - wolves_stats['fg_pct']:+.1f}%")

print("=" * 80)
print(f"\n✅ Análise concluída! Todos os gráficos foram salvos com o prefixo '{OUTPUT_PREFIX}'")
print("=" * 80)
