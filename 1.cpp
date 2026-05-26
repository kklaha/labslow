#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <time.h>

const int M = 20;  // Количество строк
const int N = 15;  // Количество столбцов

int main(int argc, char *argv[]) {
    int rank, size;
    double start_time, end_time;
    
    // Инициализация MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    start_time = MPI_Wtime();
    
    // Вычисляем количество строк для каждого процесса
    int rows_per_process = M / size;
    int remainder = M % size;
    
    // Определяем количество строк для текущего процесса
    int local_rows;
    if (rank < remainder) {
        local_rows = rows_per_process + 1;
    } else {
        local_rows = rows_per_process;
    }
    
    // Определяем начальную строку для текущего процесса
    int start_row = 0;
    for (int i = 0; i < rank; i++) {
        if (i < remainder) {
            start_row += rows_per_process + 1;
        } else {
            start_row += rows_per_process;
        }
    }
    
    // Выделяем память для локальной матрицы
    int *local_matrix = (int*)malloc(local_rows * N * sizeof(int));
    if (local_matrix == NULL) {
        printf("Ошибка выделения памяти в процессе %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    // Генерируем случайные числа для локальной матрицы
    srand(time(NULL) + rank);
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < N; j++) {
            local_matrix[i * N + j] = rand() % 101;  // Случайные числа от 0 до 100
        }
    }
    
    // Выводим локальную матрицу (только для отладки, можно закомментировать)
    printf("Процесс %d: обрабатываю строки %d-%d\n", rank, start_row, start_row + local_rows - 1);
    printf("Процесс %d: локальная матрица:\n", rank);
    for (int i = 0; i < local_rows; i++) {
        printf("[");
        for (int j = 0; j < N; j++) {
            printf("%3d", local_matrix[i * N + j]);
            if (j < N - 1) printf(", ");
        }
        printf("]\n");
    }
    printf("\n");
    
    // Находим минимумы в каждой строке локальной матрицы
    int *local_minima = (int*)malloc(local_rows * sizeof(int));
    if (local_minima == NULL) {
        printf("Ошибка выделения памяти для минимумов в процессе %d\n", rank);
        free(local_matrix);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    
    for (int i = 0; i < local_rows; i++) {
        int min_val = local_matrix[i * N + 0];
        for (int j = 1; j < N; j++) {
            if (local_matrix[i * N + j] < min_val) {
                min_val = local_matrix[i * N + j];
            }
        }
        local_minima[i] = min_val;
    }
    
    // Выводим локальные минимумы
    printf("Процесс %d: локальные минимумы:\n", rank);
    for (int i = 0; i < local_rows; i++) {
        printf("  Строка %d: %d\n", start_row + i, local_minima[i]);
    }
    printf("\n");
    
    // Собираем все минимумы на процессе 0
    int *global_minima = NULL;
    int *recv_counts = NULL;
    int *displs = NULL;
    
    if (rank == 0) {
        global_minima = (int*)malloc(M * sizeof(int));
        if (global_minima == NULL) {
            printf("Ошибка выделения памяти для глобальных минимумов\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
        // Массивы для MPI_Gatherv (так как процессы могут иметь разное количество строк)
        recv_counts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
        if (recv_counts == NULL || displs == NULL) {
            printf("Ошибка выделения памяти для служебных массивов\n");
            free(global_minima);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
        // Заполняем recv_counts и displs
        int offset = 0;
        for (int i = 0; i < size; i++) {
            if (i < remainder) {
                recv_counts[i] = rows_per_process + 1;
            } else {
                recv_counts[i] = rows_per_process;
            }
            displs[i] = offset;
            offset += recv_counts[i];
        }
    }
    
    // Собираем данные с помощью MPI_Gatherv (так как размеры могут различаться)
    MPI_Gatherv(local_minima, local_rows, MPI_INT,
                global_minima, recv_counts, displs, MPI_INT,
                0, MPI_COMM_WORLD);
    
    end_time = MPI_Wtime();
    
    // Выводим результат на процессе 0
    if (rank == 0) {
        printf("\n========== РЕЗУЛЬТАТ ==========\n");
        printf("Матрица %dx%d, процессов: %d\n", M, N, size);
        printf("Время выполнения: %.6f секунд\n\n", end_time - start_time);
        
        printf("Минимальные элементы в каждой строке:\n");
        for (int i = 0; i < M; i++) {
            printf("Строка %2d: минимум = %3d\n", i, global_minima[i]);
        }

   free(local_matrix);
    free(local_minima);
    
    MPI_Finalize();
    return 0;
}
