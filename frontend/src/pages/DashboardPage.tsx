import React from 'react';
import { CreateTaskForm } from '../components/dashboard/CreateTaskForm';
import { TaskListTable } from '../components/dashboard/TaskListTable';
import { useTaskList } from '../hooks/useTaskList';
import type { TaskResponse } from '../types/task';

interface DashboardPageProps {
  onSelectTask: (taskId: string) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({ onSelectTask }) => {
  const { tasks, loading, error, refresh } = useTaskList(true, 4000);

  return (
    <div className="max-w-4xl mx-auto space-y-8 pb-16">
      <CreateTaskForm onTaskCreated={(task: TaskResponse) => onSelectTask(task.id)} />

      <TaskListTable
        tasks={tasks}
        loading={loading}
        error={error}
        onSelectTask={onSelectTask}
        onRefresh={refresh}
      />
    </div>
  );
};
