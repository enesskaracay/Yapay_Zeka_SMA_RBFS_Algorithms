import pygame
import sys
import heapq
import random 

# ==========================================
# GENEL AYARLAR (SETTINGS)
# ==========================================
SCREEN_WIDTH = 630
SCREEN_HEIGHT = 640
TITLE = "Project 4: Informed Search (RBFS & SMA*)"

# Renk tanımları (RGB formatında)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)            # Duvar rengi
YELLOW = (255, 255, 0)        # Nihai yol rengi
RED = (255, 0, 0)             # Pacman (Başlangıç)
GREEN = (0, 255, 0)           # Hedef (Yem)
VISITED_COLOR = (255, 0, 255) # Algoritmanın denediği yollar (Magenta)
GRID_LINE_COLOR = (40, 40, 40)

FPS = 60
GRID_WIDTH_CELLS = 21
GRID_HEIGHT_CELLS = 20
CELL_WIDTH = SCREEN_WIDTH // GRID_WIDTH_CELLS
CELL_HEIGHT = 600 // GRID_HEIGHT_CELLS 

# SMA* için Bellek Limiti (Düğüm sayısı)
# Küçük tutuyoruz ki algoritmanın "unutma" (hafıza dolunca silme) mekanizması çalışsın ve gözüksün.
SMA_MEMORY_LIMIT =15

# Harita Tasarımı (String listesi olarak)
TEST_MAP = [
    "WWWWWWWWWWWWWWWWWWWWW",
    "W.....  .....  .....W",
    "W.WWWW  WWWWW  WWWW.W",
    "W....W....W....W....W",
    "W....W....W....W....W",
    "W....W....W....W....W",
    "W.WWWW  WWWWW  WWWW.W",
    "W.                 .W",
    "W.WWWW    WWW    W..W",
    "W....W.....W.....W..W",
    "W....W.....W.....W..W",
    "W....W.....WP....W..W",
    "W.WWWW    WWW    W..W",
    "W.                 .W",
    "W.WWWWW       WWWWW.W",
    "W.W...W.......W..TW.W",
    "W...................W",
    "W...................W",
    "WWWWWWWWWWWWWWWWWWWWW",
]

# ==========================================
# INFORMED SEARCH ALGORİTMALARI (Mantık Kısmı)
# ==========================================

class InformedSearchAlgorithms:
    def __init__(self, grid_map):
        self.grid_map = grid_map
        self.rows = len(grid_map)
        self.cols = len(grid_map[0])
        
        # Ağırlıklı graf (Weighted Graph) için maliyetler sözlüğü
        self.random_costs = {} 
        self.randomize_costs()

        # RBFS algoritmasının ziyaret sırasını tutan liste (Görselleştirme için)
        self.rbfs_visited_order = []
        # RBFS istatistik sayacı
        self.rbfs_nodes_expanded = 0

    def randomize_costs(self):
        """
        Haritadaki her bir kareye (duvarlar hariç hepsine bakılır) 
        1 ile 10 arasında rastgele bir 'geçiş maliyeti' atar.
        Bu sayede en kısa yol her zaman en mantıklı yol olmayabilir (pahalı yollar).
        """
        self.random_costs = {}
        for r in range(self.rows):
            for c in range(self.cols):
                self.random_costs[(c, r)] = random.randint(1, 10)

    def get_neighbors(self, node):
        """
        Verilen koordinatın (node) sağ, sol, yukarı, aşağısına bakar.
        Duvar ('W') olmayan ve harita sınırları içindeki komşuları listeler.
        """
        c, r = node
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        neighbors = []
        for dc, dr in directions:
            nc, nr = c + dc, r + dr
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if self.grid_map[nr][nc] != 'W':
                    neighbors.append((nc, nr))
        return neighbors

    def get_cost(self, node):
        """g(n) hesaplanırken o karenin önceden belirlenmiş rastgele maliyetini döndürür."""
        return self.random_costs.get(node, 1)

    def heuristic(self, node, goal):
        """
        Manhattan Distance (Sezgisel Fonksiyon) - h(n)
        Bu fonksiyon hedefe olan 'kuş uçuşu' mesafeyi (ızgara üzerinde) tahmin eder.
        Pacman sadece dikey/yatay hareket edebildiği için Manhattan en uygunudur.
        Formül: |x1 - x2| + |y1 - y2|
        """
        x1, y1 = node
        x2, y2 = goal
        return abs(x1 - x2) + abs(y1 - y2)

    def calculate_path_cost(self, path):
        """Bulunan yolun toplam gerçek maliyetini (g) hesaplar."""
        total_cost = 0
        if not path: return 0
        # Başlangıç karesinin maliyeti dahil edilmez, sonraki adımlar toplanır
        for node in path[1:]: 
            total_cost += self.get_cost(node)
        return total_cost

    # ---------------------------------------------------------
    # 1. RBFS (Recursive Best-First Search)
    # ---------------------------------------------------------
    def run_rbfs(self, start, goal):
        """
        RBFS algoritmasını başlatan 'wrapper' (sarmalayıcı) fonksiyon.
        Özyineleme (recursion) başlamadan önceki hazırlıkları yapar.
        """
        self.rbfs_visited_order = [] 
        self.rbfs_nodes_expanded = 0 # Sayacı sıfırla
        
        # Başlangıç düğümü oluşturuluyor.
        # f(n) = g(n) + h(n) -> Başlangıçta g=0 olduğu için f = h(n) olur.
        start_node = {
            'pos': start,
            'g': 0,
            'f': self.heuristic(start, goal),
            'parent': None
        }
        
        try:
            # Algoritmayı "Sonsuz" (float('inf')) bir limit (f_limit) ile başlatıyoruz.
            result_node, _ = self._rbfs(start_node, goal, float('inf'))
        except RecursionError:
            print("(!) HATA: Maksimum özyineleme derinliği aşıldı.")
            return [], []

        # Eğer hedef bulunduysa, parent (ebeveyn) referanslarını takip ederek yolu oluştur
        path = []
        if result_node:
            curr = result_node
            while curr:
                path.append(curr['pos'])
                curr = curr['parent']
            path.reverse() # Sondan başa bulduğumuz için ters çeviriyoruz
            
        return self.rbfs_visited_order, path, self.rbfs_nodes_expanded

    def _rbfs(self, node, goal, f_limit):
        """
        RBFS'in kalbi olan Özyineli (Recursive) fonksiyon.
        Mantık: En iyi görünen yoldan git. Eğer o yolun maliyeti (f) limiti aşarsa 
        geri dön (backtrack) ve diğer alternatif yolu dene.
        """
        
        # Görselleştirme listesine ekle
        self.rbfs_visited_order.append(node['pos'])
        self.rbfs_nodes_expanded += 1

        # 1. Base Case: Hedef bulundu mu?
        if node['pos'] == goal:
            return node, None

        # 2. Komşuları (çocuk düğümleri) bul
        neighbors_pos = self.get_neighbors(node['pos'])
        if not neighbors_pos:
            return None, float('inf') # Gidecek yer yoksa sonsuz maliyet döndür

        # 3. Halefleri (successors) oluştur
        successors = []
        for n_pos in neighbors_pos:
            # Geldiğimiz ebeveyne hemen geri dönmeyi engelle (Döngü optimizasyonu)
            if node['parent'] and n_pos == node['parent']['pos']:
                continue
            
            # g(n): Başlangıçtan buraya kadar olan maliyet
            g_new = node['g'] + self.get_cost(n_pos)
            # h(n): Buradan hedefe tahmini maliyet
            h_new = self.heuristic(n_pos, goal)
            
            # f(n) hesaplama (Pathmax kuralı):
            # Bir çocuğun maliyeti, ebeveyninden düşük görünemez. Tutarlılık için max alınır.
            f_new = max(g_new + h_new, node['f'])
            
            successors.append({
                'pos': n_pos,
                'g': g_new,
                'f': f_new,
                'parent': node
            })

        if not successors:
            return None, float('inf')

        # 4. Döngü: En iyi yolu dene, limit aşılırsa geri sar
        while True:
            # Çocukları f değerine (maliyet) göre sırala: En düşük (en iyi) en başta
            successors.sort(key=lambda x: x['f'])
            best = successors[0] # En iyi aday
            
            # KİLİT NOKTA: Eğer en iyi adayın maliyeti bile bize verilen limiti aşıyorsa
            # bu yoldan vazgeç. (Backtracking burada olur)
            if best['f'] > f_limit:
                return None, best['f'] 

            # İkinci en iyi alternatifi bul (Alternatif rotamız)
            if len(successors) > 1:
                alternative = successors[1]['f']
            else:
                alternative = float('inf')

            # Recursive (Özyineli) Çağrı:
            # Limit olarak: Mevcut limit ile alternatif yolun maliyetinden küçük olanı seç.
            result, best['f'] = self._rbfs(best, goal, min(f_limit, alternative))

            # Sonuç bulunduysa yukarı taşı
            if result is not None:
                return result, None

    # ---------------------------------------------------------
    # 2. SMA* (Simplified Memory-Bounded A*)
    # ---------------------------------------------------------
    def run_sma_star(self, start, goal, memory_limit=SMA_MEMORY_LIMIT):
        """
        SMA*: A* algoritması gibidir ama hafızası (kuyruk boyutu) sınırlıdır.
        Hafıza dolduğunda en 'kötü' (f değeri en yüksek) düğümü unutur/siler.
        """
        # Priority Queue (Öncelik Kuyruğu): Her zaman maliyeti en düşük olanı en öne koyar.
        # Yapısı: (f_değeri, g_değeri, koordinat, ebeveyn)
        start_h = self.heuristic(start, goal)
        pq = []
        heapq.heappush(pq, (start_h, 0, start, None))
        
        came_from = {}
        cost_so_far = {start: 0}
        visited_order = []
        nodes_expanded = 0 

        while pq:
            # --- BELLEK KONTROLÜ (MEMORY BOUND) ---
            # Eğer kuyruk boyutu (hafıza) limiti aştıysa yer açmamız lazım.
            if len(pq) > memory_limit:
                # 1. Kuyruğu f değerine göre büyükten küçüğe sırala (en kötüleri başa al)
                pq.sort(key=lambda x: x[0], reverse=True) 
                
                # 2. En kötü düğümü (f değeri en yüksek olanı) listeden at (FORGETTING - UNUTMA)
                removed = pq.pop(0) 
                
                # 3. Listeyi tekrar Heap yapısına çevir (Verimlilik için)
                heapq.heapify(pq) 
                # (Not: Unutulan yola tekrar ihtiyaç duyulursa algoritma orayı baştan hesaplar)

            if not pq: break

            # En iyi düğümü (maliyeti en düşük olanı) seç ve işle
            curr_f, curr_g, curr_pos, parent_pos = heapq.heappop(pq)
            nodes_expanded += 1

            # Görselleştirme için ziyaret edildi diye işaretle
            if curr_pos not in visited_order:
                visited_order.append(curr_pos)

            # Hedefe ulaştık mı?
            if curr_pos == goal:
                came_from[curr_pos] = parent_pos
                path = self._reconstruct_path(came_from, start, goal)
                return visited_order, path, nodes_expanded
            
            # Daha önce buraya daha ucuz bir yoldan geldiysek, bu pahalı yolu işleme
            if curr_pos in cost_so_far and curr_g > cost_so_far[curr_pos]:
               continue

            came_from[curr_pos] = parent_pos
            cost_so_far[curr_pos] = curr_g

            # Komşuları gez
            for next_node in self.get_neighbors(curr_pos):
                new_cost = curr_g + self.get_cost(next_node) # g(n)
                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    new_h = self.heuristic(next_node, goal)  # h(n)
                    new_f = new_cost + new_h                 # f(n)
                    
                    # Yeni düğümü kuyruğa ekle
                    heapq.heappush(pq, (new_f, new_cost, next_node, curr_pos))

        return visited_order, [], nodes_expanded

    def _reconstruct_path(self, came_from, start, goal):
        """Algoritma hedefi bulunca, geriye doğru iz sürerek yolu çizer."""
        current = goal
        path = []
        if goal not in came_from: return []
        while current != start:
            path.append(current)
            current = came_from.get(current)
            if current is None: break
        path.append(start)
        path.reverse()
        return path

# ==========================================
# GÖRSELLEŞTİRME VE MAIN (Oyun Döngüsü)
# ==========================================

class Project4Visualizer:
    def __init__(self):
        """
        Görselleştirici sınıfı başlatılırken yapılan temel ayarlar.
        Pygame kütüphanesi başlatılır, pencere boyutu ayarlanır.
        """
        pygame.init()
        # Pencere boyutunu ayarla
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        # Pencere başlığını ayarla
        pygame.display.set_caption(TITLE)
        # FPS (kare hızı) kontrolü için saat nesnesi
        self.clock = pygame.time.Clock()
        # Ekrana yazı yazmak için font (yazı tipi) ayarı
        self.font = pygame.font.SysFont("Arial", 18)

        self.grid_map = []
        self.walls = []
        self.start_pos = (0, 0)
        self.goal_pos = (0, 0)

        # Haritayı yükle ve analiz et
        self._load_map()
        # Algoritma sınıfını başlat (Harita bilgisini gönder)
        self.solver = InformedSearchAlgorithms(self.grid_map)

        # Durum değişkenleri
        self.visited_cells = []  # Ekranda boyanacak gezilmiş kareler
        self.final_path = []     # En son çizilecek sarı yol
        self.animation_queue = [] # Animasyon için sıraya alınmış kareler
        self.animation_speed = 5 # Animasyon hızı (Bir döngüde kaç kare boyanacak)
        self.state = "idle"      # Oyun durumu: 'idle' (beklemede) veya 'animating' (oynuyor)
        self.current_algo_name = "None"

    def _load_map(self):
        """
        Yukarıdaki TEST_MAP string listesini okur.
        Duvarların, başlangıcın (P) ve hedefin (T) koordinatlarını kaydeder.
        """
        self.grid_map = []
        for r, row_str in enumerate(TEST_MAP):
            grid_row = []
            for c, char in enumerate(row_str):
                grid_row.append(char)
                # Karakterin tipine göre listelere ekle
                if char == 'W':
                    self.walls.append((c, r))
                elif char == 'P':
                    self.start_pos = (c, r)
                elif char == 'T':
                    self.goal_pos = (c, r)
            self.grid_map.append(grid_row)

    def run_algorithm(self, algo_type):
        """
        Kullanıcı bir tuşa bastığında (1 veya 2) bu fonksiyon çağrılır.
        Seçilen algoritmayı çalıştırır ve sonuçları animasyon kuyruğuna doldurur.
        """
        # Önceki çizimleri temizle
        self.visited_cells = []
        self.final_path = []
        self.state = "animating" # Durumu animasyona çek
        
        print(f"\n--- {algo_type} Baslatiliyor ---")
        
        nodes_expanded = 0
        
        # Hangi algoritma seçildiyse onu çalıştır
        if algo_type == "RBFS":
            self.current_algo_name = "RBFS (Recursive)"
            self.animation_queue, self.final_path, nodes_expanded = self.solver.run_rbfs(self.start_pos, self.goal_pos)
        
        elif algo_type == "SMA*":
            self.current_algo_name = f"SMA* (Limit: {SMA_MEMORY_LIMIT})"
            self.animation_queue, self.final_path, nodes_expanded = self.solver.run_sma_star(self.start_pos, self.goal_pos)

        # --- RAPORLAMA KISMI ---
        # Hocanın isteyebileceği metrikleri konsola yazdırıyoruz.
        path_cost = self.solver.calculate_path_cost(self.final_path)
        path_len = len(self.final_path)
        
        print(f"SONUC RAPORU ({algo_type}):")
        if self.final_path:
            print(f" > Durum: HEDEF BULUNDU")
            print(f" > Toplam Yol Maliyeti (Cost): {path_cost}")
            print(f" > Yol Uzunlugu (Adim): {path_len}")
            print(f" > Genisletilen Dugum Sayisi (Nodes Expanded): {nodes_expanded}")
        else:
            print(f" > Durum: HEDEF BULUNAMADI")
            print(f" > Genisletilen Dugum Sayisi: {nodes_expanded}")
        print("---------------------------------")

    def draw(self):
        """
        Ekrana her karede (frame) çizim yapan fonksiyondur.
        Sırayla arka plan, duvarlar, gezilen yerler ve oyuncular çizilir.
        """
        # 1. Ekranı siyaha boya (Temizle)
        self.screen.fill(BLACK)

        # 2. Duvarları çiz (Mavi kareler)
        for c, r in self.walls:
            rect = pygame.Rect(c * CELL_WIDTH, r * CELL_HEIGHT, CELL_WIDTH, CELL_HEIGHT)
            pygame.draw.rect(self.screen, BLUE, rect)
            pygame.draw.rect(self.screen, (0,0,50), rect, 1) # Kenarlık

        # 3. Algoritmanın gezdiği kareleri çiz (Magenta rengi)
        # Bu liste animasyon sırasında yavaş yavaş dolar.
        for c, r in self.visited_cells:
            # Başlangıç ve hedef karelerinin üzerine boyama yapma
            if (c, r) == self.start_pos or (c, r) == self.goal_pos: continue
            
            rect = pygame.Rect(c * CELL_WIDTH, r * CELL_HEIGHT, CELL_WIDTH, CELL_HEIGHT)
            pygame.draw.rect(self.screen, VISITED_COLOR, rect)
            pygame.draw.rect(self.screen, (50, 0, 50), rect, 1) # Kenarlık

        # 4. Eğer işlem bittiyse ve yol bulunduysa, en kısa yolu çiz (Sarı)
        if self.state == "finished":
            for i, (c, r) in enumerate(self.final_path):
                if (c, r) == self.start_pos or (c, r) == self.goal_pos: continue
                rect = pygame.Rect(c * CELL_WIDTH, r * CELL_HEIGHT, CELL_WIDTH, CELL_HEIGHT)
                pygame.draw.rect(self.screen, YELLOW, rect)

        # 5. Başlangıç (Pacman-Kırmızı) ve Hedef (Yeşil) dairelerini çiz
        sx, sy = self.start_pos
        gx, gy = self.goal_pos
        # Dairelerin merkezini hesapla
        pygame.draw.circle(self.screen, RED, (sx * CELL_WIDTH + CELL_WIDTH//2, sy * CELL_HEIGHT + CELL_HEIGHT//2), CELL_WIDTH//2 - 2)
        pygame.draw.circle(self.screen, GREEN, (gx * CELL_WIDTH + CELL_WIDTH//2, gy * CELL_HEIGHT + CELL_HEIGHT//2), CELL_WIDTH//2 - 2)

        # 6. Izgara çizgilerini (Grid lines) çiz
        for x in range(0, SCREEN_WIDTH, CELL_WIDTH):
            pygame.draw.line(self.screen, GRID_LINE_COLOR, (x, 0), (x, 600))
        for y in range(0, 600, CELL_HEIGHT):
            pygame.draw.line(self.screen, GRID_LINE_COLOR, (0, y), (SCREEN_WIDTH, y))

        # 7. Alt Bilgi Panelini çiz (Gri alan)
        pygame.draw.rect(self.screen, (30, 30, 30), (0, 600, SCREEN_WIDTH, 40))
        
        # Duruma göre ekrana yazı yaz
        if self.state == "idle":
            info = "SECIM: [1] RBFS   -   [2] SMA* -   [R] Agirliklari Degistir"
        else:
            info = f"Calisiyor: {self.current_algo_name}..."
        
        text_surf = self.font.render(info, True, WHITE)
        self.screen.blit(text_surf, (15, 610))

    def update(self):
        """
        Oyun mantığının güncellendiği yer.
        Animasyon sırasındaki kareleri kuyruktan (animation_queue) alıp
        görünür listeye (visited_cells) aktarır.
        """
        if self.state == "animating":
            # Hıza bağlı olarak her döngüde birkaç kare birden ekle
            for _ in range(self.animation_speed):
                if self.animation_queue:
                    node = self.animation_queue.pop(0)
                    # Eğer daha önce boyamadıysak listeye ekle
                    if node not in self.visited_cells:
                        self.visited_cells.append(node)
                else:
                    # Kuyruk bittiyse animasyon bitmiştir
                    self.state = "finished"
                    break

    def run(self):
        """
        Ana Oyun Döngüsü (Main Loop).
        Program kapatılana kadar sürekli çalışır.
        """
        running = True
        while running:
            # --- Olayları Dinle (Event Handling) ---
            for event in pygame.event.get():
                # Pencere kapatma (Çarpı) tuşuna basıldı mı?
                if event.type == pygame.QUIT:
                    running = False
                
                # Klavyeden bir tuşa basıldı mı?
                if event.type == pygame.KEYDOWN:
                    # Eğer animasyon oynamıyorsa tuşları dinle
                    if self.state != "animating":
                        if event.key == pygame.K_1:
                            self.run_algorithm("RBFS") # 1'e basınca RBFS
                        elif event.key == pygame.K_2:
                            self.run_algorithm("SMA*") # 2'ye basınca SMA*
                        elif event.key == pygame.K_r:
                            # R'ye basınca harita ağırlıklarını (maliyetleri) değiştir
                            self.solver.randomize_costs()
                            self.visited_cells = []
                            self.final_path = []
                            self.state = "idle"
                            print(">>> Harita maliyetleri (Weights) degistirildi.")

            # --- Güncelleme ve Çizim ---
            self.update() # Mantığı güncelle
            self.draw()   # Ekrana çiz
            
            # Ekranı yenile (Double buffering)
            pygame.display.flip()
            
            # FPS kilidi (Saniyede 60 kare)
            self.clock.tick(FPS)

        # Döngüden çıkınca Pygame'i kapat
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    app = Project4Visualizer()
    app.run()